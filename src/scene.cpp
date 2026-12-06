#include "scene.h"

#include "utilities.h"

#include <glm/gtc/matrix_inverse.hpp>
#include <glm/gtx/string_cast.hpp>
#include "json.hpp"

#include "cube.h"
#include "icosphere.h"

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

#ifdef SDF_ANIMATION
            //adding animated sphere
            if (sdfData.contains("ANIMATE") && sdfData["ANIMATE"].get<bool>()) {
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
                localCSGNodes.push_back(sphere);

                CSGNode root{};
                root.binary_op = BinaryOp(0.1f, true, OP_UNION);
                root.type = NODETYPE_BINARY;
                root.sign = true;
                root.left = cpuRootIdx;
                root.right = (int)localCSGNodes.size() - 1;
                localCSGNodes.push_back(root);
                cpuRootIdx = (int)localCSGNodes.size() - 1;

            }
#endif

            gpuRootIdx = ConvertToGPUTree(cpuRootIdx, localCSGNodes, gpuNodeList, primitiveList, binaryOpList, parents, activeNodes); 


#ifdef SDF_ANIMATION
            //ne wroot is always the last GPU node, and the sphere comes right before it
            if (cpuRootIdx == (int)localCSGNodes.size() - 1 && sdfData.contains("ANIMATE")) {
                animPrimIdx = gpuNodeList[gpuNodeList.size() - 2].idx_in_type; //the sphere
            }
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
