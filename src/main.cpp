#include "image.h"
#include "scene.h"
#include "sceneStructs.h"
#include "sceneUtils.h"
#include "utilities.h"

#include <glm/glm.hpp>
#include <glm/gtx/transform.hpp>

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

float zoom, theta, phi;
glm::vec3 cameraPosition;
glm::vec3 ogLookAt; // for recentering the camera

Scene* scene;
GuiDataContainer* guiData;
RenderState* renderState;

int width;
int height;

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

    window = glfwCreateWindow(width, height, "CIS 565 Path Tracer", NULL, NULL);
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
    if(renderMode == kRenderModeDebugView){
        overlay.setColorMode(gpu::OverlayColorBrickId);
        overlay.setColor(glm::vec4(1.0f));
    }
    else if(scene->hasSdf){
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
        }

#ifdef SDF_ANIMATION
        if (sdfPruning && scene->animPrimIdx >= 0) {
            ImGui::SeparatorText("Animation");
            ImGui::Checkbox("Play", &animPlaying);
            ImGui::SliderFloat("Speed", &animSpeed, 0.0f, 4.0f);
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

    // Record
    sdfPruning->setBinaryOps(ops);

#ifdef SDF_ANIMATION
    if (!sdfPruning || scene->animPrimIdx < 0 || !animPlaying) {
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

    zoom *= std::pow(0.9f, (float)yoffset); //zoom is the distance from the camera from lookAt, not the amount we're zooming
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
