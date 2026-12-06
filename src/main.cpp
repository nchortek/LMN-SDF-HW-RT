#include "image.h"
#include "scene.h"
#include "sceneStructs.h"
#include "sceneUtils.h"
#include "utilities.h"

#include <glm/glm.hpp>
#include <glm/gtx/transform.hpp>
#include <glm/gtc/quaternion.hpp>

#include <GLFW/glfw3.h>
#include "imgui.h"

#include "vk/context.h"
#include "vk/renderer.h"
#include "vk/swapchain.h"
#include "vk/gpuscene.h"

#include "sdf/bricks.h"
#include "sdf/pruning.h"
#include "sdf/baking.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <random>

static std::string startTimeString;

// For camera controls
static bool leftMousePressed = false;
static bool rightMousePressed = false;
static bool middleMousePressed = false;
static double lastX;
static double lastY;

static bool camchanged = true;
static bool showGui = true;
static bool enableDOF = false;

#ifdef SDF_ANIMATION
static bool animPlaying = true;
static float animSpeed = 1.0f;
static double animTime = 0.0; //accumulated, so pausing doesn't make the sphere jump
static bool whaleActive = false; //whale scene: hidden until W is pressed
static double whaleTime = 0.0; //time since the whale last appeared
#endif

// Mutually excluse render modes, read by raygen to determine shading logic
enum RenderMode
{
    kRenderModePathTracer,
    kRenderModeDirectLighting,
    kRenderModeDebugView
};

static int renderMode = kRenderModePathTracer;
static int debugViewMode = gpu::kDebugViewBricks;
static int samplesPerPixel = 1;
static bool enableAo = false;
static int aoSamples = 4;
static float aoRadius = .1f;
static bool enableSolidFaceTest = true;

static bool enableAnimatedSphere = false;
static float blendScale = 1.0f;

#ifdef SDF_THROWABLES
// Running state for a throwable
struct Projectile {
    bool active = false;
    glm::vec3 pos = glm::vec3(0.0f);
    glm::vec3 vel = glm::vec3(0.0f);
    glm::mat3 rot = glm::mat3(1.0f);
    uint32_t op = OP_UNION;
    float k = 0.0f;
    float size = 0.3f;
};
static std::vector<Projectile> projectiles;
static int nextSlot = 0;
static bool throwRequested = false;
static int throwOp = OP_UNION;
static float throwSpeed = 0.2f;
static float throwSize = 0.3f;
static float throwBlend = 0.25f;

// Rain mode! 
// Spawn throwables at random positions at top of BBOX
static bool rainMode = false;
static float rainRate = 1.5f;
static float rainAccum = 0.0f; // fractional shapes owed, so the rate works at any frame rate
static std::mt19937 throwRng(123);

// GUI-only op choice: pick union/sub/inter at random per launch
static constexpr int kThrowOpRandom = -1;
#endif

float zoom, theta, phi;
glm::vec3 cameraPosition;
glm::vec3 ogLookAt; // for recentering the camera

Scene* scene;
GuiDataContainer* guiData;
RenderState* renderState;

int width;
int height;

// Set to true to run full screen on the primary monitor at a fixed resolution,
// whatever the scene's RES is
static constexpr bool kFullscreen = true;
static constexpr int kFullscreenWidth = 1920;
static constexpr int kFullscreenHeight = 1080;

std::unique_ptr<VulkanContext> context;
std::unique_ptr<Swapchain> swapchain;
std::unique_ptr<GpuScene> gpuScene;
std::unique_ptr<SdfPruning> sdfPruning;
std::unique_ptr<SdfBaking> sdfBaking;
std::unique_ptr<Renderer> renderer;

GLFWwindow* window;
GuiDataContainer* imguiData = NULL;

// Forward declarations for window loop and interactivity
bool initGLFW();
void updateCamera();
void cleanup();
void errorCallback(int error, const char* description);
void keyCallback(GLFWwindow *window, int key, int scancode, int action, int mods);
void mousePositionCallback(GLFWwindow* window, double xpos, double ypos);
void mouseButtonCallback(GLFWwindow* window, int button, int action, int mods);
void scrollCallback(GLFWwindow* window, double xoffset, double yoffset);

std::string currentTimeString()
{
    time_t now;
    time(&now);
    char buf[sizeof "0000-00-00_00-00-00z"];
    strftime(buf, sizeof buf, "%Y-%m-%d_%H-%M-%Sz", gmtime(&now));
    return std::string(buf);
}

//-------------------------------
//----------SETUP STUFF----------
//-------------------------------

bool initGLFW()
{
    glfwSetErrorCallback(errorCallback);

    if (!glfwInit())
    {
        fprintf(stderr, "Failed to initialize GLFW\n");
        return false;
    }

    // We're using Vulkan, so avoid creating an OpenGL context 
    glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
    glfwWindowHint(GLFW_RESIZABLE, GLFW_FALSE);

    if (!glfwVulkanSupported())
    {
        glfwTerminate();
        fprintf(stderr, "Vulkan not supported by GLFW\n");
        return false;
    }

    // Passing a monitor makes the window full screen and switches that monitor's video mode to width x height
    GLFWmonitor* monitor = kFullscreen ? glfwGetPrimaryMonitor() : NULL;
    window = glfwCreateWindow(width, height, "CIS 565 Path Tracer", monitor, NULL);
    if (!window)
    {
        glfwTerminate();
        fprintf(stderr, "Failed to create GLFW window\n");
        return false;
    }

    glfwSetKeyCallback(window, keyCallback);
    glfwSetCursorPosCallback(window, mousePositionCallback);
    glfwSetMouseButtonCallback(window, mouseButtonCallback);
    glfwSetScrollCallback(window, scrollCallback);

    return true;
}

void errorCallback(int error, const char* description)
{
    fprintf(stderr, "%s\n", description);
}

// Sets the raygen flags so that only the selected RenderMode is enabled
void updateRenderMode()
{
    renderer->setDirectLightingMode(renderMode == kRenderModeDirectLighting);
    renderer->setDebugView(renderMode == kRenderModeDebugView);
    renderer->setSkyLight(scene->hasSdf);
    
    //brick wireframe colors
    BrickOverlay& overlay = renderer->getBrickOverlay();
    if(renderMode == kRenderModeDebugView || scene->hasSdf){
        overlay.setColorMode(gpu::OverlayColorHeight);
        overlay.setColor(glm::vec4(1.0f));
    }
    
    renderer->resetRenderedFrameCount();
}

// Note: bricks is null unless the scene's SDF comes from a .bricks file (no CSG)
bool init(const bricksutil::BricksFile* bricks)
{
    if (!initGLFW())
    {
        return false;
    }

    // Initialize VulkanContext
    context = std::make_unique<VulkanContext>();
    
    //validation off for nvidia systems profiling init(window, false)
    if (!context->init(window))
    {
        fprintf(stderr, "Failed to initialize VulkanContext\n");
        return false;
    }

    // Initialize Swapchain
    swapchain = std::make_unique<Swapchain>();
    
    if (!swapchain->init(*context, width, height))
    {
        fprintf(stderr, "Failed to initialize Swapchain\n");
        return false;
    }

    // Create SDF Pruning and Baking objs
    if(scene->hasCsg) {
        sdfPruning = std::make_unique<SdfPruning>();
        if(!sdfPruning -> init(*context, *scene)) {
            fprintf(stderr, "Failed to initialize SdfPruning\n");
            return false;
        }

        sdfBaking = std::make_unique<SdfBaking>();
        if(!sdfBaking -> init(*context)) {
            fprintf(stderr, "Failed to initialize SdfBaking\n");
            return false;
        }
    }

    // Initialize GPU scene data
    gpuScene = std::make_unique<GpuScene>();
    {
        const sceneutil::FlatScene flatScene = sceneutil::flattenScene(*scene);
        if (!gpuScene->init(*context, flatScene, scene->sdfMaterialIdx, sdfPruning.get(), sdfBaking.get(), bricks))
        {
            fprintf(stderr, "Failed to initialize GpuScene\n");
            return false;
        }
    }

    // Initialize Renderer
    renderer = std::make_unique<Renderer>();

    if (!renderer->init(*context, *swapchain, window, width, height, *gpuScene))
    {
        fprintf(stderr, "Failed to initialize Renderer\n");
        return false;
    }

    renderer->setMaxTraceDepth(renderState->traceDepth);

    // SDF scenes start in the direct lighting render mode
    renderMode = scene->hasSdf ? kRenderModeDirectLighting : kRenderModePathTracer;
    updateRenderMode();

    renderer->setSolidFaceTest(enableSolidFaceTest);

    return true;
}

void InitImguiData(GuiDataContainer* guiData)
{
    imguiData = guiData;
}

#ifdef SDF_THROWABLES
// Resize parked prim(behind cam) and move to pos
Primitive makeProjectilePrim(int slot, const glm::vec3& pos, const glm::mat3& rot, float size) {
    Primitive prim = scene->primitiveList[scene->throwShapes[slot].primIdx];
    switch (prim.type) {
        case PRIMITIVE_SPHERE:
            prim.sphere.radius = glm::vec4(0.5f * size);
            break;
        case PRIMITIVE_BOX:
            prim.box.sizes = glm::vec4(size, size, size, 0.0f);
            break;
        case PRIMITIVE_CYLINDER:
            prim.cylinder.height = size;
            prim.cylinder.radius = 0.5f * size;
            break;
        default:
            break;
    }
    prim.m_row0 = glm::vec4(rot[0], -glm::dot(rot[0], pos));
    prim.m_row1 = glm::vec4(rot[1], -glm::dot(rot[1], pos));
    prim.m_row2 = glm::vec4(rot[2], -glm::dot(rot[2], pos));
    return prim;
}

// Position SDF behind camera out of sight
void parkProjectile(int slot) {
    projectiles[slot].active = false;
    for (const int primIdx : { scene->throwShapes[slot].primIdx, scene->throwShapes[slot].groupPrimIdx }) {
        sdfPruning->queueAnimatedPrimitive((uint32_t)primIdx, scene->primitiveList[primIdx]);
    }
}

// Largest bounding radius of the three shapes=
static float shapeBoundingRadius(float size) {
    return 0.87f * size;
}

// Random 3D rotation
static glm::mat3 randomRotation() {
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    glm::quat q(gauss(throwRng), gauss(throwRng), gauss(throwRng), gauss(throwRng));
    return glm::mat3_cast(glm::normalize(q));
}

static uint32_t pickThrowOp() {
    if (throwOp != kThrowOpRandom) {
        return (uint32_t)throwOp;
    }
    std::uniform_int_distribution<int> pick(0, 1);
    const uint32_t ops[2] = { OP_UNION, OP_SUB };
    return ops[pick(throwRng)];
}

// Takes the next slot and throws
static bool launchNextSlot(const glm::vec3& pos, const glm::vec3& vel, bool recycle) {
    int slot = -1;
    const int count = (int)projectiles.size();
    for (int n = 0; n < count; n++) {
        const int candidate = (nextSlot + n) % count;
        if (recycle || !projectiles[candidate].active) {
            slot = candidate;
            break;
        }
    }
    if (slot < 0) {
        return false;
    }
    nextSlot = (slot + 1) % count;

    parkProjectile(slot);

    Projectile& proj = projectiles[slot];
    proj.active = true;
    proj.pos = pos;
    proj.vel = vel;
    proj.rot = randomRotation();
    proj.op = pickThrowOp();
    proj.k = throwBlend;
    proj.size = throwSize;
    return true;
}

// Ray vs AABB
static bool rayAabb(const glm::vec3& origin, const glm::vec3& dir, const glm::vec3& lo, const glm::vec3& hi,
                    float& tEnter, float& tExit) {
    const glm::vec3 invDir = 1.0f / dir;
    const glm::vec3 t0 = (lo - origin) * invDir;
    const glm::vec3 t1 = (hi - origin) * invDir;
    const glm::vec3 tNear = glm::min(t0, t1);
    const glm::vec3 tFar = glm::max(t0, t1);
    tEnter = std::max(tNear.x, std::max(tNear.y, tNear.z));
    tExit = std::min(tFar.x, std::min(tFar.y, tFar.z));
    return tEnter <= tExit && tExit > 0.0f;
}

// Throw mode! Launches along the view direction
void throwProjectile() {
    const Camera& cam = renderState->camera;
    const float r = shapeBoundingRadius(throwSize);

    //shoot primitive in whichever direction the mouse is pointing
    double mx, my;
    int winW, winH;
    glfwGetCursorPos(window, &mx, &my);
    glfwGetWindowSize(window, &winW, &winH);
    if (winW <= 0 || winH <= 0) {
        return;
    }
    const float px = (float)mx * cam.resolution.x /winW;
    const float py = (float)my * cam.resolution.y /winH;

    const glm::vec3 dir = glm::normalize(cam.view + cam.right * cam.pixelLength.x * (px - 0.5f * cam.resolution.x) - cam.up * cam.pixelLength.y * (py - 0.5f * cam.resolution.y));

    float tEnter, tExit;
    if (!rayAabb(cam.position, dir, sdfPruning->getAabbMin(), sdfPruning->getAabbMax(), tEnter, tExit)) {
        return; // looking away from the scene: nothing to throw at
    }

    const float t = std::max(tEnter + r, r + 0.25f * throwSize);
    const glm::vec3 pos = cam.position + dir * t;
    const glm::vec3 vel = dir * throwSpeed; // straight line along the view direction
    launchNextSlot(pos, vel, true);
}

// Rain mode!
void rainProjectile() {
    const glm::vec3 lo = sdfPruning->getAabbMin();
    const glm::vec3 hi = sdfPruning->getAabbMax();
    const float r = shapeBoundingRadius(throwSize);

    std::uniform_real_distribution<float> randX(lo.x + r, hi.x - r);
    std::uniform_real_distribution<float> randZ(lo.z + r, hi.z - r);
    const glm::vec3 pos(randX(throwRng), hi.y - r, randZ(throwRng));
    const glm::vec3 vel(0.0f, -throwSpeed, 0.0f);
    launchNextSlot(pos, vel, false);
}
#endif

// LOOK: Un-Comment to check ImGui Usage
void RenderImGui()
{
    Gui& gui = renderer->getGui();
    gui.beginFrame();

    if (showGui)
    {
        ImGui::Begin("Path Tracer Analytics");

        //ImGui::Text("Traced Depth %d", imguiData->TracedDepth);
        ImGui::Text("Application average %.3f ms/frame (%.1f FPS)", 1000.0f / ImGui::GetIO().Framerate, ImGui::GetIO().Framerate);

        if (ImGui::Checkbox("Enable Depth Of Field", &enableDOF))
        {
            renderer->setDepthOfField(enableDOF);
            renderer->resetRenderedFrameCount();
        }

        // Each radio button sets renderMode to its own value when clicked
        ImGui::SeparatorText("Render Mode");
        bool renderModeChanged = ImGui::RadioButton("Path Tracer", &renderMode, kRenderModePathTracer)
            || ImGui::RadioButton("Direct Lighting", &renderMode, kRenderModeDirectLighting)
            || ImGui::RadioButton("Debug View", &renderMode, kRenderModeDebugView);

        // Debug view sub choice (bricks, pruning cells, or voxels)
        if (renderMode == kRenderModeDebugView)
        {
            ImGui::Indent();
            if (ImGui::RadioButton("Bricks", &debugViewMode, gpu::kDebugViewBricks)
                || ImGui::RadioButton("Pruning Cells", &debugViewMode, gpu::kDebugViewCells)
                || ImGui::RadioButton("Voxels", &debugViewMode, gpu::kDebugViewVoxels))
            {
                renderer->setDebugViewMode(debugViewMode);
            }
            ImGui::Unindent();
        }
        else if (renderMode == kRenderModePathTracer && ImGui::SliderInt("Samples / pixel", &samplesPerPixel, 1, 32))
        {
            renderer->setSamplesPerPixel(static_cast<uint32_t>(samplesPerPixel));
        }
        else if (renderMode == kRenderModeDirectLighting)
        {
            if (ImGui::Checkbox("Enable AO", &enableAo)) {
                renderer->setAmbientOcclusion(enableAo);
            }
            if (ImGui::SliderInt("AO Samples", &aoSamples, 1, 64)) {
                renderer->setAoSamples(aoSamples);
            }
            if (ImGui::SliderFloat("AO Radius", &aoRadius, 0.01, 0.5)) {
                renderer->setAoRadius(aoRadius);
            }
        }

        if (renderModeChanged)
        {
            updateRenderMode();
        }

        if (ImGui::Checkbox("Solid Face Test", &enableSolidFaceTest))
        {
            renderer->setSolidFaceTest(enableSolidFaceTest);
            renderer->resetRenderedFrameCount();
        }

        //Brick wireframe overlay
        if(sdfPruning){
            ImGui::SeparatorText("Brick Overlay");
            BrickOverlay& overlay = renderer->getBrickOverlay();

            static bool showBricks = false;
            if(ImGui::Checkbox("Show Bricks", &showBricks)){
                overlay.setEnabled(showBricks);
            }
            ImGui::Text("%u bricks", gpuScene->getSdfBrickCount());

            const glm::vec3 lo = sdfPruning->getAabbMin();
            const glm::vec3 hi = sdfPruning->getAabbMax();
            const float brickSize = (hi.x-lo.x)/64.0f;
            const float low = lo.y - brickSize;
            const float high = hi.y + brickSize;
            
            static float sliceMin = low;
            static float sliceMax = high;
            ImGui::SliderFloat("Slice min Y", &sliceMin, low, high);
            ImGui::SliderFloat("Slice max Y", &sliceMax, low, high);

            overlay.setYParams(glm::vec4(sliceMin, sliceMax, sliceMin, sliceMax));

            bool rebake = gpuScene->getRebakeEveryFrame();
            if (ImGui::Checkbox("Rebake every frame", &rebake)) {
                gpuScene->setRebakeEveryFrame(rebake);
            }

            // CSG EDITS
            ImGui::SeparatorText("CSG Editing");
            if (ImGui::SliderFloat("Blend Scale", &blendScale, 0.0f, 10.0f)) { renderer->resetRenderedFrameCount(); }

#ifdef SDF_THROWABLES
            if (!scene->throwShapes.empty()) {
                ImGui::SeparatorText("Throwables");
                if (ImGui::RadioButton("Throw (press F)", !rainMode)) { rainMode = false; }
                ImGui::SameLine();
                if (ImGui::RadioButton("Rain", rainMode)) { rainMode = true; }
                if (rainMode) {
                    ImGui::SliderFloat("Rain rate", &rainRate, 0.5f, 30.0f);
                }
                const int prevThrowOp = throwOp;
                ImGui::RadioButton("Union", &throwOp, OP_UNION); ImGui::SameLine();
                ImGui::RadioButton("Subtract", &throwOp, OP_SUB); ImGui::SameLine();
                ImGui::RadioButton("Intersect", &throwOp, OP_INTER); ImGui::SameLine();
                ImGui::RadioButton("Random", &throwOp, kThrowOpRandom);
                if (throwOp == OP_INTER) {
                    ImGui::TextDisabled("Scene shows only where it overlaps the thrown shapes");
                }
                if (throwOp != prevThrowOp) {
                    renderer->resetRenderedFrameCount(); // entering/leaving intersect changes the whole scene
                }

                // When exiting intersect mode make sure we can see everything
                if (prevThrowOp == OP_INTER && throwOp != OP_INTER) {
                    for (int i = 0; i < (int)projectiles.size(); i++) {
                        if (projectiles[i].active && projectiles[i].op == OP_INTER) {
                            parkProjectile(i);
                        }
                    }
                    renderer->resetRenderedFrameCount();
                }
                ImGui::SliderFloat("Speed", &throwSpeed, 0.01f, 2.0f);
                ImGui::SliderFloat("Size", &throwSize, 0.05f, 1.0f);
                ImGui::SliderFloat("Blend", &throwBlend, 0.0f, 0.3f);
                if (ImGui::Button("Reset")) {
                    for (int i = 0; i < (int)projectiles.size(); i++) {
                        parkProjectile(i);
                    }
                    renderer->resetRenderedFrameCount();
                }
            }
#endif
        }

#ifdef SDF_ANIMATION
        if (sdfPruning && scene->swim) {
            ImGui::SeparatorText("Animation");
            ImGui::Text("Whale (press W): %s", whaleActive ? "flying" : "hidden");
        }
#endif

        // Each scope's GPU time, averaged over the last N frames
        ImGui::SeparatorText("GPU timings");
        const GpuTimer& gpuTimer = renderer->getGpuTimer();

        for (uint32_t i = 0; i < GpuTimer::kScopeCount; i++)
        {
            const GpuScope scope = static_cast<GpuScope>(i);
            ImGui::Text("%s: %.3f ms", GpuTimer::getScopeName(scope), gpuTimer.getAverageMs(scope));
        }

        ImGui::End();
    }
    gui.renderFrame();
}

#ifdef SDF_ANIMATION
//Whale swim
//Every primitive carries an animGroup in pad0: 0 = static (monument), 1 = whale body, 2 = tail, 3 = left flipper, 4 = right flipper
static std::vector<Primitive> swimRestPrims; //rest pose of the animated block, captured once
static uint32_t swimFirst = 0; //index of the first animated primitive

// Rotation by deg about axis through pivot, then translation by offset
static glm::mat4 aboutPivot(float deg, glm::vec3 axis, glm::vec3 pivot, glm::vec3 offset = glm::vec3(0.0f)) {
    return glm::translate(pivot + offset) * glm::rotate(glm::radians(deg), axis) * glm::translate(-pivot);
}

//active = false parks the whale far above the domain, where pruning drops it
static void updateSwim(float t, bool active) {
    if (swimRestPrims.empty()) {
        const std::vector<Primitive>& all = scene->primitiveList;
        int first = -1, last = -1;
        for (int i = 0; i < (int)all.size(); i++) {
            if (all[i].pad0 > 0.5f) {
                if (first < 0) first = i;
                last = i;
            }
        }
        if (first < 0) {
            return; // nothing tagged
        }
        swimFirst = (uint32_t)first;
        swimRestPrims.assign(all.begin() + first, all.begin() + last + 1);
    }

    const float s = scene->swimScale * kWhaleScale;
    const glm::vec3 o = scene->swimOrigin;
    const float w = 2.0f * 3.14159265f / 4.0f; // one slow swim stroke every 4 seconds

    //straight line from SWIM_ORIGIN to FLY_TO over FLY_PERIOD seconds, then wrap around
    glm::mat4 path(1.0f);
    if (scene->fly) {
        const float u = t / scene->flyPeriod - floorf(t / scene->flyPeriod);
        path = glm::translate((scene->flyTo - o) * u);
    }
    //bob up/down, pitch nose-up while rising, about the body center
    const glm::mat4 body = aboutPivot(5.0f * cosf(w * t), glm::vec3(0, 0, 1), o + s * glm::vec3(0.05f, 0, 0),
                                      glm::vec3(0, s * 0.05f * sinf(w * t), 0));
    const float flap = 12.0f * sinf(w * t);
    const glm::mat4 local[5] = {
        glm::mat4(1.0f), //static
        glm::mat4(1.0f), //body
        aboutPivot(18.0f * sinf(w * t - 0.8f), glm::vec3(0, 0, 1), o + s * glm::vec3(-0.42f, -0.30f, 0.0f)), //tail
        aboutPivot(flap,  glm::vec3(1, 0, 0), o + s * glm::vec3(0.20f, -0.34f,  0.46f)), //left flipper
        aboutPivot(-flap, glm::vec3(1, 0, 0), o + s * glm::vec3(0.20f, -0.34f, -0.46f)), //right flipper
    };

    glm::mat4 hidden(1.0f);
    if (!active) {
        const glm::vec3 lo = sdfPruning->getAabbMin();
        const glm::vec3 hi = sdfPruning->getAabbMax();
        hidden = glm::translate(glm::vec3(0.0f, 4.0f * (hi.y - lo.y), 0.0f));
    }

    std::vector<Primitive> posed = swimRestPrims;
    for (Primitive& prim : posed) {
        const int group = glm::clamp((int)(prim.pad0 + 0.5f), 0, 4);
        if (group == 0) {
            continue; //static primitive inside the animated block
        }
        // m_row0 to 2 are the rows of the world to primitive matrix
        const glm::mat4 restW = glm::transpose(glm::mat4(prim.m_row0, prim.m_row1, prim.m_row2, glm::vec4(0, 0, 0, 1)));
        const glm::mat4 motion = active ? path * body * local[group] : hidden;
        const glm::mat4 rows = glm::transpose(restW * glm::inverse(motion));
        prim.m_row0 = rows[0];
        prim.m_row1 = rows[1];
        prim.m_row2 = rows[2];
    }
    sdfPruning->setPrimitiveRange(swimFirst, posed);
}
#endif

void updateCsg() {
    if (!sdfPruning || !scene->hasCsg) {
        return;
    }

    static double lastTime = glfwGetTime();
    const double now = glfwGetTime();
    const double dt = now - lastTime;
    lastTime = now;

    // Copy ops (dont change originals)
    std::vector<BinaryOp> ops = scene->binaryOpList;
    
    // Modify all k vals
    for (BinaryOp& op : ops) {
        op = BinaryOp(op.getK() * blendScale, op.getSign(), op.getOp());
    }

#ifdef SDF_THROWABLES
    if (!scene->throwShapes.empty()) {
        if (projectiles.size() != scene->throwShapes.size()) {
            projectiles.resize(scene->throwShapes.size());
        }

        // Node signs
        std::vector<uint16_t> activeNodes = scene->activeNodes;

        // Clamp dt
        const float step = (float)std::min(dt, 0.05);

        if (rainMode) {
            rainAccum += step * rainRate;
            while (rainAccum >= 1.0f) {
                rainAccum -= 1.0f;
                rainProjectile();
            }
            throwRequested = false;
        } else {
            rainAccum = 0.0f;
            if (throwRequested) {
                throwRequested = false;
                throwProjectile();
            }
        }
        const glm::vec3 aabbMin = sdfPruning->getAabbMin();
        const glm::vec3 aabbMax = sdfPruning->getAabbMax();
        const glm::vec3 aabbCenter = 0.5f * (aabbMin + aabbMax);
        bool anyMoved = false;

        for (int i = 0; i < (int)projectiles.size(); i++) {
            Projectile& proj = projectiles[i];
            if (!proj.active) {
                continue;
            }
            anyMoved = true;

            proj.pos += proj.vel * step;

            const glm::vec3 margin(shapeBoundingRadius(proj.size));
            const bool outside = glm::any(glm::lessThan(proj.pos, aabbMin - margin)) || glm::any(glm::greaterThan(proj.pos, aabbMax + margin));
            const bool movingAway = glm::dot(proj.vel, proj.pos - aabbCenter) > 0.0f;
            if (outside && movingAway) {
                parkProjectile(i);
                continue;
            }

            const Primitive prim = makeProjectilePrim(i, proj.pos, proj.rot, proj.size);

            if (proj.op == OP_INTER) {
                sdfPruning->queueAnimatedPrimitive((uint32_t)scene->throwShapes[i].groupPrimIdx, prim);
                continue;
            }

            sdfPruning->queueAnimatedPrimitive((uint32_t)scene->throwShapes[i].primIdx, prim);

            //  union = min (+1), sub = max (-1)
            ops[scene->throwShapes[i].opIdx] = BinaryOp(proj.k, proj.op == OP_UNION, proj.op);

            // Subtraction = max(left, -right)
            if (proj.op == OP_SUB) {
                activeNodes[scene->throwShapes[i].primNodeIdx] |= (uint16_t)(1u << 15);
            }
        }

        if (anyMoved) {
            renderer->resetRenderedFrameCount();
        }


        // Union intersect blobs together
        if (throwOp == OP_INTER) {
            ops[scene->throwGroupOpIdx] = BinaryOp(0.0f, false, OP_INTER);
        }

        sdfPruning->setActiveNodes(activeNodes);
    }
#endif

    // Record
    sdfPruning->setBinaryOps(ops);

#ifdef SDF_ANIMATION
    if (scene->swim) {
        //the whale stays hidden until W is pressed; each time it appears it starts the pass from SWIM_ORIGIN
        static bool wasActive = false;
        const bool moving = whaleActive && animPlaying;
        if (moving) {
            whaleTime += dt * animSpeed;
        }
        updateSwim((float)whaleTime, whaleActive);
        if (moving || whaleActive != wasActive) {
            renderer->resetRenderedFrameCount(); //raygen still accumulates
        }
        wasActive = whaleActive;
        return;
    }

    if (scene->animPrimIdx < 0 || !animPlaying) {
        return;
    }
    animTime += dt * animSpeed;
    const float t = (float)animTime;

    //point in [-1,1] 3D
    glm::vec3 p = glm::vec3(cosf(t), cosf(t * 0.3f), sinf(t)) * sinf(t * 0.56f + 123.4f);

    //Map in the AABB, keeping the whole sphere inside. 
    const float radius = 0.2f;
    const glm::vec3 lo = sdfPruning->getAabbMin();
    const glm::vec3 hi = sdfPruning->getAabbMax();
    const glm::vec3 center = lo + radius + (p * 0.5f + 0.5f) * (hi - lo - 2.0f * radius);

    //world_to_prim is a pure translation, so the last column is -center
    Primitive prim = scene->primitiveList[scene->animPrimIdx];
    prim.m_row0[3] = -center.x;
    prim.m_row1[3] = -center.y;
    prim.m_row2[3] = -center.z;
    sdfPruning->queueAnimatedPrimitive((uint32_t)scene->animPrimIdx, prim);

    //raygen still accumulates
    renderer->resetRenderedFrameCount();
#endif
}

void mainLoop()
{
    while (!glfwWindowShouldClose(window))
    {
        glfwPollEvents();

        // Sleep as long as the window is minimized
        int curWidth = 0;
        int curHeight = 0;
        glfwGetFramebufferSize(window, &curWidth, &curHeight);
        if (curWidth == 0 || curHeight == 0)
        {
            glfwWaitEvents();
            continue;
        }

        updateCamera();
        updateCsg();

        std::string title = "SDF Render-o-matic | " 
            + utilityCore::convertIntToString(static_cast<int>(renderer->getRenderedFrameCount()))
            + " Iterations";
        glfwSetWindowTitle(window, title.c_str());

        // Render ImGui Stuff
        RenderImGui();
        
        if (!renderer->drawFrame())
        {
            fprintf(stderr, "drawFrame() call failed.\n");
            glfwSetWindowShouldClose(window, GLFW_TRUE);
        }
    }
}

void cleanup()
{
    if (context)
    {
        vkDeviceWaitIdle(context->getDevice());
    }
    
    renderer.reset();
    sdfPruning.reset();
    sdfBaking.reset();
    gpuScene.reset();
    swapchain.reset();
    context.reset();

    glfwDestroyWindow(window);
    glfwTerminate();
}

//-------------------------------
//-------------MAIN--------------
//-------------------------------

int main(int argc, char** argv)
{
    startTimeString = currentTimeString();

    if (argc < 2)
    {
        printf("Usage: %s SCENEFILE.json\n", argv[0]);
        return 1;
    }

    const char* sceneFile = argv[1];

    // Load scene file
    scene = new Scene(sceneFile);

    //Create Instance for ImGUIData
    guiData = new GuiDataContainer();

    // Set up camera stuff from loaded path tracer settings
    renderState = &scene->state;
    Camera& cam = renderState->camera;
    if (kFullscreen)
    {
        scene->setResolution(kFullscreenWidth, kFullscreenHeight);
    }
    width = cam.resolution.x;
    height = cam.resolution.y;

    glm::vec3 view = glm::normalize(cam.view);
    glm::vec3 up = glm::normalize(cam.up);

    cameraPosition = cam.position;

    // compute phi (horizontal) and theta (vertical) relative 3D axis
    // so, (0 0 1) is forward, (0 1 0) is up
    glm::vec3 viewXZ = glm::vec3(view.x, 0.0f, view.z);
    glm::vec3 viewZY = glm::vec3(0.0f, view.y, view.z);
    phi = glm::acos(glm::dot(glm::normalize(viewXZ), glm::vec3(0, 0, -1)));
    theta = glm::acos(glm::dot(glm::normalize(viewZY), glm::vec3(0, 1, 0)));
    ogLookAt = cam.lookAt;
    zoom = glm::length(cam.position - ogLookAt);

    // SDF scenes without a CSG tree load prebaked bricks from disk
    bricksutil::BricksFile bricks;
    const bool useBricksFile = scene->hasSdf && !scene->hasCsg;
    if (useBricksFile)
    {
        if (!bricksutil::readBricks(scene->sdfBricksPath.c_str(), bricks))
        {
            return 1;
        }

        printf("Loaded %s: brickCount %u, domainMin (%g, %g, %g), voxelSize %g, band %g\n",
            scene->sdfBricksPath.c_str(),
            bricks.brickCount,
            bricks.domainMin[0],
            bricks.domainMin[1],
            bricks.domainMin[2],
            bricks.voxelSize,
            bricks.band);
    }

    // Initialize our rendering infrastructure
    if (!init(useBricksFile ? &bricks : nullptr)) {
        // Initialization failed
        return 1;
    }

    // Initialize ImGui Data
    InitImguiData(guiData);

    // GLFW main loop
    mainLoop();
    cleanup();

    return 0;
}

void updateCamera()
{
    Camera& cam = renderState->camera;

    if (camchanged)
    {
        renderer->resetRenderedFrameCount();
        cameraPosition.x = zoom * sin(phi) * sin(theta);
        cameraPosition.y = zoom * cos(theta);
        cameraPosition.z = zoom * cos(phi) * sin(theta);

        cam.view = -glm::normalize(cameraPosition);
        glm::vec3 v = cam.view;
        glm::vec3 u = glm::vec3(0, 1, 0);//glm::normalize(cam.up);
        glm::vec3 r = glm::normalize(glm::cross(v, u));
        cam.up = glm::normalize(glm::cross(r, v));
        cam.right = r;

        cam.position = cameraPosition;
        cameraPosition += cam.lookAt;
        cam.position = cameraPosition;
        camchanged = false;
    }

    renderer->setCameraParams({
        cam.position,
        cam.view,
        cam.right,
        cam.up,
        cam.pixelLength
    });
}

//-------------------------------
//------INTERACTIVITY SETUP------
//-------------------------------

void keyCallback(GLFWwindow* window, int key, int scancode, int action, int mods)
{
    if (action == GLFW_PRESS)
    {
        switch (key)
        {
            case GLFW_KEY_ESCAPE:
                glfwSetWindowShouldClose(window, GLFW_TRUE);
                break;
            case GLFW_KEY_S:
                showGui = !showGui;
                break;
#ifdef SDF_THROWABLES
            case GLFW_KEY_F:
                throwRequested = true;
                break;
#endif
#ifdef SDF_ANIMATION
            case GLFW_KEY_W:
                whaleActive = !whaleActive;
                whaleTime = 0.0;
                break;
#endif
            case GLFW_KEY_SPACE:
                camchanged = true;
                renderState = &scene->state;
                Camera& cam = renderState->camera;
                cam.lookAt = ogLookAt;
                break;
        }
    }
}

void mouseButtonCallback(GLFWwindow* window, int button, int action, int mods)
{
    if (renderer->getGui().wantsMouse())
    {
        return;
    }

    leftMousePressed = (button == GLFW_MOUSE_BUTTON_LEFT && action == GLFW_PRESS);
    rightMousePressed = (button == GLFW_MOUSE_BUTTON_RIGHT && action == GLFW_PRESS);
    middleMousePressed = (button == GLFW_MOUSE_BUTTON_MIDDLE && action == GLFW_PRESS);
}

void scrollCallback(GLFWwindow* window, double xoffset, double yoffset){
    if (renderer->getGui().wantsMouse()){
        return; //prevent scrolling over imGui panel
    }

    zoom *= std::pow(0.97f, (float)yoffset); //zoom is the distance from the camera from lookAt, not the amount we're zooming
    camchanged = true;
}

void mousePositionCallback(GLFWwindow* window, double xpos, double ypos)
{
    if (xpos == lastX && ypos == lastY)
    {
        return; // otherwise, clicking back into window causes re-start
    }

    if (leftMousePressed)
    {
        // compute new camera parameters
        phi -= (xpos - lastX) / width;
        theta -= (ypos - lastY) / height;
        theta = std::fmax(0.001f, std::fmin(theta, PI));
        camchanged = true;
    }
    else if (rightMousePressed)
    {
        renderState = &scene->state;
        Camera& cam = renderState->camera;

        //pixelLength = world size of one pixel at distance 1
        const float dx = (float)(xpos - lastX) * zoom * cam.pixelLength.x;
        const float dy = (float)(ypos - lastY) * zoom * cam.pixelLength.y;

        cam.lookAt -= dx * cam.right;
        cam.lookAt += dy * cam.up;
        camchanged = true;
    }
    else if (middleMousePressed)
    {
        renderState = &scene->state;
        Camera& cam = renderState->camera;
        glm::vec3 forward = cam.view;
        forward.y = 0.0f;
        forward = glm::normalize(forward);
        glm::vec3 right = cam.right;
        right.y = 0.0f;
        right = glm::normalize(right);

        cam.lookAt -= (float)(xpos - lastX) * right * 0.01f;
        cam.lookAt += (float)(ypos - lastY) * forward * 0.01f;
        camchanged = true;
    }

    lastX = xpos;
    lastY = ypos;
}
