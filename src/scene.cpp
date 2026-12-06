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
    camera.resolution.x = cameraData["RES"][0];
    camera.resolution.y = cameraData["RES"][1];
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

    //calculate fov based on resolution
    float yscaled = tan(fovy * (PI / 180));
    float xscaled = (yscaled * camera.resolution.x) / camera.resolution.y;
    float fovx = (atan(xscaled) * 180) / PI;
    camera.fov = glm::vec2(fovx, fovy);

    camera.view = glm::normalize(camera.lookAt - camera.position);
    camera.right = glm::normalize(glm::cross(camera.view, camera.up));
    camera.pixelLength = glm::vec2(2 * xscaled / (float)camera.resolution.x,
        2 * yscaled / (float)camera.resolution.y);

    //set up render camera stuff
    int arraylen = camera.resolution.x * camera.resolution.y;
    state.image.resize(arraylen);
    std::fill(state.image.begin(), state.image.end(), glm::vec3(0.0f));
}
