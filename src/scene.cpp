#include "scene.h"

#include "utilities.h"

#include <glm/gtc/matrix_inverse.hpp>
#include <glm/gtx/string_cast.hpp>
#include "json.hpp"

#include "cube.h"
#include "icosphere.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <unordered_map>

using namespace std;
using json = nlohmann::json;

Scene::Scene(string filename)
{
    meshes.reserve(2);
    meshes.push_back(generateCube());
    meshes.push_back(generateIcosphere(kIcosphereSubdivisions));

    cout << "Reading scene from " << filename << " ..." << endl;
    cout << " " << endl;
    auto ext = filename.substr(filename.find_last_of('.'));
    if (ext == ".json")
    {
        loadFromJSON(filename);
    }
    else
    {
        cout << "Couldn't read from " << filename << endl;
        exit(-1);
    }
}

#ifdef SDF_THROWABLES
// Make throwable primitive behind camera
static Primitive makeParkedShape(PrimitiveType type, uint32_t color, const glm::vec3& parkPos) {
    Primitive prim{};
    prim.m_row0 = glm::vec4(1, 0, 0, -parkPos.x);
    prim.m_row1 = glm::vec4(0, 1, 0, -parkPos.y);
    prim.m_row2 = glm::vec4(0, 0, 1, -parkPos.z);
    prim.type = type;
    prim.color = color;
    return prim;
}

static uint32_t hsvToRgb(float h, float s, float v) {
    auto channel = [&](float n) {
        const float k = std::fmod(n + h * 6.0f, 6.0f);
        const float c = v - v * s * std::max(0.0f, std::min({ k, 4.0f - k, 1.0f }));
        return (uint32_t)std::lround(c * 255.0f);
    };
    return channel(5.0f) | (channel(3.0f) << 8) | (channel(1.0f) << 16);
}

// Cycle between cube/cylinder/sphere
static std::vector<Primitive> makeThrowableShapes(int count, const glm::vec3& aabbMin, const glm::vec3& aabbMax) {
    const glm::vec3 parkPos = aabbMax + (aabbMax - aabbMin);
    const float size = 1.0f;

    std::vector<Primitive> shapes;
    shapes.reserve(count);
    // Rotate hue color
    const float saturation = .73f;
    const float goldenRatio = 0.618f;

    for (int i = 0; i < count; i++) {
        const float hue = std::fmod(i * goldenRatio, 1.0f);
        const uint32_t color = hsvToRgb(hue, saturation, 1.0f);

        switch (i % 3) {
            case 0: {
                Primitive sphere = makeParkedShape(PRIMITIVE_SPHERE, color, parkPos);
                sphere.sphere.radius = glm::vec4(0.5f * size);
                shapes.push_back(sphere);
                break;
            }
            case 1: {
                Primitive box = makeParkedShape(PRIMITIVE_BOX, color, parkPos);
                box.box.sizes = glm::vec4(size, size, size, 0.0f);
                shapes.push_back(box);
                break;
            }
            default: {
                Primitive cylinder = makeParkedShape(PRIMITIVE_CYLINDER, color, parkPos);
                cylinder.cylinder.height = size;
                cylinder.cylinder.radius = 0.5f * size;
                shapes.push_back(cylinder);
                break;
            }
        }
    }
    return shapes;
}

static int appendThrowables(std::vector<CSGNode>& nodes, int rootIdx, const glm::vec3& aabbMin, const glm::vec3& aabbMax) {
    const std::vector<Primitive> shapes = makeThrowableShapes(kNumThrowShapes, aabbMin, aabbMax);
    const int chainRoot = appendShapes(nodes, rootIdx, shapes);
    return appendShapeGroup(nodes, chainRoot, shapes);
}
#endif

#ifdef SDF_ANIMATION
static int appendAnimatedSphere(std::vector<CSGNode>& nodes, int rootIdx) {
    CSGNode sphere{};
    sphere.primitive.sphere = { .radius = glm::vec4(0.2f) };
    sphere.primitive.m_row0 = glm::vec4(1,0,0,0);
    sphere.primitive.m_row1 = glm::vec4(0,1,0,0);
    sphere.primitive.m_row2 = glm::vec4(0,0,1,0);
    sphere.primitive.type = PRIMITIVE_SPHERE;
    sphere.primitive.color = 0xaaaaff;
    sphere.type = NODETYPE_PRIMITIVE;
    sphere.left = sphere.right = -1;
    sphere.sign = true;
    nodes.push_back(sphere);

    CSGNode root{};
    root.binary_op = BinaryOp(0.1f, true, OP_UNION);
    root.type = NODETYPE_BINARY;
    root.sign = true;
    root.left = rootIdx;
    root.right = (int)nodes.size() - 1;
    nodes.push_back(root);
    return (int)nodes.size() - 1;
}

static int findAnimatedSphere(const std::vector<GPUNode>& gpuNodes) {
    return gpuNodes[gpuNodes.size() - 2].idx_in_type;
}

//Scales one primitive by s about o: sizes times s, and world->primitive [R | t] becomes [R | s*(R*o + t) - R*o],
//so its SDF becomes s * d(o + (p - o) / s), the same shape s times larger around o
static void scalePrimitive(Primitive& prim, float s, const glm::vec3& o) {
    glm::vec4* rows[3] = { &prim.m_row0, &prim.m_row1, &prim.m_row2 };
    for (glm::vec4* row : rows) {
        const float ro = glm::dot(glm::vec3(*row), o);
        row->w = s * (ro + row->w) - ro;
    }
    switch (prim.type) {
        case PRIMITIVE_SPHERE:
            prim.sphere.radius.x *= s;
            break;
        case PRIMITIVE_BOX:
            //sizes.w is the corner rounding, packed relative to the box size, so it stays as is
            prim.box.sizes.x *= s;
            prim.box.sizes.y *= s;
            prim.box.sizes.z *= s;
            break;
        case PRIMITIVE_CYLINDER:
            prim.cylinder.height *= s;
            prim.cylinder.radius *= s;
            break;
        case PRIMITIVE_CONE:
            prim.cone.radius *= s;
            prim.cone.height *= s;
            break;
    }
    prim.extrude_rounding *= s;
}

//Whale's x extent at its authored size, relative to o, from each primitive's local bounding box
static glm::vec2 whaleExtentX(const std::vector<CSGNode>& nodes, const glm::vec3& o) {
    glm::vec2 ext(0.0f);
    for (const CSGNode& node : nodes) {
        if (node.type != NODETYPE_PRIMITIVE || node.primitive.pad0 < 0.5f) {
            continue;
        }
        const Primitive& prim = node.primitive;
        glm::vec3 h(0.0f); //half extents in primitive space
        switch (prim.type) {
            case PRIMITIVE_SPHERE: h = glm::vec3(prim.sphere.radius.x); break;
            case PRIMITIVE_BOX: h = 0.5f * glm::vec3(prim.box.sizes); break;
            case PRIMITIVE_CYLINDER: h = glm::vec3(prim.cylinder.radius, 0.5f * prim.cylinder.height, prim.cylinder.radius); break;
            case PRIMITIVE_CONE: h = glm::vec3(prim.cone.radius, 0.5f * prim.cone.height, prim.cone.radius); break;
        }
        //world->primitive is [R | t], so the box center is -R^T t and its world x half extent is sum_j |R[j].x| * h[j]
        const glm::vec4 rows[3] = { prim.m_row0, prim.m_row1, prim.m_row2 };
        float centerX = 0.0f, halfX = 0.0f;
        for (int j = 0; j < 3; j++) {
            centerX -= rows[j].x * rows[j].w;
            halfX += std::abs(rows[j].x) * h[j];
        }
        ext.x = std::min(ext.x, centerX - halfX - o.x);
        ext.y = std::max(ext.y, centerX + halfX - o.x);
    }
    return ext;
}

//Moves one primitive by offset: world->primitive [R | t] becomes [R | t - R*offset]
static void translatePrimitive(Primitive& prim, const glm::vec3& offset) {
    prim.m_row0.w -= glm::dot(glm::vec3(prim.m_row0), offset);
    prim.m_row1.w -= glm::dot(glm::vec3(prim.m_row1), offset);
    prim.m_row2.w -= glm::dot(glm::vec3(prim.m_row2), offset);
}

//Scales every whale primitive (animGroup > 0) by s about o, plus the blend radius of every operator whose whole
//subtree is whale, so its smooth joins keep their shape, then moves it by offset. Returns whether the subtree at idx is all whale
static bool scaleWhale(std::vector<CSGNode>& nodes, int idx, float s, const glm::vec3& o, const glm::vec3& offset) {
    if (nodes[idx].type == NODETYPE_PRIMITIVE) {
        if (nodes[idx].primitive.pad0 < 0.5f) {
            return false;
        }
        scalePrimitive(nodes[idx].primitive, s, o);
        translatePrimitive(nodes[idx].primitive, offset);
        return true;
    }
    const bool left = scaleWhale(nodes, nodes[idx].left, s, o, offset);
    const bool right = scaleWhale(nodes, nodes[idx].right, s, o, offset);
    if (left && right) {
        const BinaryOp op = nodes[idx].binary_op;
        nodes[idx].binary_op = BinaryOp(op.getK() * s, op.getSign(), op.getOp());
    }
    return left && right;
}
#endif

void Scene::loadFromJSON(const std::string& jsonName)
{
    std::ifstream f(jsonName);
    json data = json::parse(f);
    const auto& materialsData = data["Materials"];
    std::unordered_map<std::string, uint32_t> MatNameToID;
    for (const auto& item : materialsData.items())
    {
        const auto& name = item.key();
        const auto& p = item.value();
        Material newMaterial{};
        // TODO: handle materials loading differently
        if (p["TYPE"] == "Diffuse")
        {
            const auto& col = p["RGB"];
            newMaterial.color = glm::vec3(col[0], col[1], col[2]);
        }
        else if (p["TYPE"] == "Emitting")
        {
            const auto& col = p["RGB"];
            newMaterial.color = glm::vec3(col[0], col[1], col[2]);
            newMaterial.emittance = p["EMITTANCE"];
        }
        else if (p["TYPE"] == "Specular")
        {
            const auto& col = p["RGB"];
            newMaterial.color = glm::vec3(col[0], col[1], col[2]);
            newMaterial.hasReflective = 1.0;
        }
        else if (p["TYPE"] == "Glass")
        {
            const auto& col = p["RGB"];
            newMaterial.color = glm::vec3(col[0], col[1], col[2]);
            newMaterial.hasRefractive = 1.0;
            newMaterial.indexOfRefraction = p.value("IOR", 1.55f);
        }
        MatNameToID[name] = materials.size();
        materials.emplace_back(newMaterial);
    }

    // Load SDF scene data
    if (data.contains("SDF"))
    {
        const auto& sdfData = data["SDF"];

        // Construct the .bricks filepath relative to the working directory
        const std::filesystem::path bricksPath = std::filesystem::path(jsonName).parent_path()
            / sdfData["BRICKS"].get<std::string>();
        hasSdf = true;
        sdfBricksPath = bricksPath.string();
        sdfMaterialIdx = MatNameToID.at(sdfData["MATERIAL"]);

        if(sdfData.contains("CSG")){
        const std::filesystem::path csgPath = std::filesystem::path(jsonName).parent_path()
            / sdfData["CSG"].get<std::string>();

            string sdfCsgPath = csgPath.string();

            std::vector<CSGNode> localCSGNodes;

            int cpuRootIdx = load_csg_scene(sdfCsgPath, localCSGNodes, paddedAABBmin, paddedAABBmax);

            swim = sdfData.contains("SWIM") && sdfData["SWIM"].get<bool>();
            if (sdfData.contains("SWIM_SCALE")) {
                swimScale = sdfData["SWIM_SCALE"].get<float>();
            }
            if (sdfData.contains("SWIM_ORIGIN")) {
                const auto& o = sdfData["SWIM_ORIGIN"];
                swimOrigin = glm::vec3(o[0].get<float>(), o[1].get<float>(), o[2].get<float>());
            }
            if (sdfData.contains("FLY_TO")) {
                const auto& f = sdfData["FLY_TO"];
                fly = true;
                flyTo = glm::vec3(f[0].get<float>(), f[1].get<float>(), f[2].get<float>());
            }
            if (sdfData.contains("FLY_PERIOD")) {
                flyPeriod = sdfData["FLY_PERIOD"].get<float>();
            }

#ifdef SDF_ANIMATION
            //resize the whale before the tree is flattened, so the GPU lists already hold the scaled whale
            if (swim && kWhaleScale != 1.0f) {
                glm::vec3 offset(0.0f);
                if (fly) {
                    //SWIM_ORIGIN and FLY_TO are for the authored size, and the whale flies along +x. Move both ends so the
                    //tail still starts and the nose still ends where they do at the authored size, whatever kWhaleScale is
                    const glm::vec2 ext = whaleExtentX(localCSGNodes, swimOrigin);
                    offset.x = (1.0f - kWhaleScale) * ext.x;
                    flyTo.x += (1.0f - kWhaleScale) * ext.y;
                }
                scaleWhale(localCSGNodes, cpuRootIdx, kWhaleScale, swimOrigin, offset);
                swimOrigin += offset;
            }
#endif

            // Extra nodes appended after the throwable
            int nodesAfterThrowables = 0;

            // Throwables first, animated sphere last
#ifdef SDF_THROWABLES
            cpuRootIdx = appendThrowables(localCSGNodes, cpuRootIdx, paddedAABBmin, paddedAABBmax);
#endif
#ifdef SDF_ANIMATION
            const bool animate = sdfData.contains("ANIMATE") && sdfData["ANIMATE"].get<bool>();
            if (animate) {
                cpuRootIdx = appendAnimatedSphere(localCSGNodes, cpuRootIdx);
                nodesAfterThrowables = 2;
            }
#endif

            gpuRootIdx = ConvertToGPUTree(cpuRootIdx, localCSGNodes, gpuNodeList, primitiveList, binaryOpList, parents, activeNodes);

#ifdef SDF_ANIMATION
            if (animate) {
                animPrimIdx = findAnimatedSphere(gpuNodeList);
            }
#endif

#ifdef SDF_THROWABLES
            // Find GPU side throwable prim slots
            throwShapes = findShapes(gpuNodeList, kNumThrowShapes, nodesAfterThrowables + 2 * kNumThrowShapes);
            throwGroupOpIdx = findShapeGroup(gpuNodeList, throwShapes, nodesAfterThrowables);
            std::cout << "throw slots: " << throwShapes.size() << " (chain prims " << throwShapes.front().primIdx
                      << ".." << throwShapes.back().primIdx << ", group prims " << throwShapes.front().groupPrimIdx
                      << ".." << throwShapes.back().groupPrimIdx << ", group op " << throwGroupOpIdx << ")" << std::endl;
#endif

            nodeCount = (int)localCSGNodes.size();

            hasCsg = true;

            std::cout << "CSG nodes: " << nodeCount << std::endl;
            std::cout << "prims: " << primitiveList.size() << std::endl;
            std::cout << "ops: " << binaryOpList.size() << std::endl;
            std::cout << "gpu root: " << gpuRootIdx << std::endl;
            std::cout << "paddedAABBMin " << glm::to_string(paddedAABBmin) << std::endl;
            std::cout << "paddedAABBMax  " << glm::to_string(paddedAABBmax) << std::endl;
        }
    }

    // Objects is optional, since a scene may contain only an SDF
    const json objectsData = data.value("Objects", json::array());
    for (const auto& p : objectsData)
    {
        const auto& type = p["TYPE"];
        Geom newGeom;
        MeshInstance instance{};

        if (type == "cube")
        {
            newGeom.type = CUBE;
            instance.meshIndex = kCubeMeshIndex;
        }
        else
        {
            newGeom.type = SPHERE;
            instance.meshIndex = kSphereMeshIndex;
        }

        newGeom.materialid = MatNameToID.at(p["MATERIAL"]);
        const auto& trans = p["TRANS"];
        const auto& rotat = p["ROTAT"];
        const auto& scale = p["SCALE"];
        newGeom.translation = glm::vec3(trans[0], trans[1], trans[2]);
        newGeom.rotation = glm::vec3(rotat[0], rotat[1], rotat[2]);
        newGeom.scale = glm::vec3(scale[0], scale[1], scale[2]);
        newGeom.transform = utilityCore::buildTransformationMatrix(
            newGeom.translation, newGeom.rotation, newGeom.scale);
        newGeom.inverseTransform = glm::inverse(newGeom.transform);
        newGeom.invTranspose = glm::inverseTranspose(newGeom.transform);

        instance.materialId = newGeom.materialid;
        instance.modelMatrix = newGeom.transform;
        meshInstances.push_back(instance);

        geoms.push_back(newGeom);
    }
    const auto& cameraData = data["Camera"];
    Camera& camera = state.camera;
    RenderState& state = this->state;
    float fovy = cameraData["FOVY"];
    state.iterations = cameraData["ITERATIONS"];
    state.traceDepth = cameraData["DEPTH"];
    state.imageName = cameraData["FILE"];
    const auto& pos = cameraData["EYE"];
    const auto& lookat = cameraData["LOOKAT"];
    const auto& up = cameraData["UP"];
    camera.position = glm::vec3(pos[0], pos[1], pos[2]);
    camera.lookAt = glm::vec3(lookat[0], lookat[1], lookat[2]);
    camera.up = glm::vec3(up[0], up[1], up[2]);

    camera.view = glm::normalize(camera.lookAt - camera.position);
    camera.right = glm::normalize(glm::cross(camera.view, camera.up));

    camera.fov.y = fovy;
    setResolution(cameraData["RES"][0], cameraData["RES"][1]);
}

void Scene::setResolution(int width, int height)
{
    Camera& camera = state.camera;
    camera.resolution = glm::ivec2(width, height);

    //calculate fov based on resolution
    float yscaled = tan(camera.fov.y * (PI / 180));
    float xscaled = (yscaled * camera.resolution.x) / camera.resolution.y;
    camera.fov.x = (atan(xscaled) * 180) / PI;

    camera.pixelLength = glm::vec2(2 * xscaled / (float)camera.resolution.x,
        2 * yscaled / (float)camera.resolution.y);

    //set up render camera stuff
    int arraylen = camera.resolution.x * camera.resolution.y;
    state.image.resize(arraylen);
    std::fill(state.image.begin(), state.image.end(), glm::vec3(0.0f));
}
