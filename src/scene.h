#pragma once

#define SDF_ANIMATION
#define SDF_THROWABLES

#include "sceneStructs.h"
#include <vector>
#include "sdf/csg.h"

#ifdef SDF_THROWABLES
constexpr int kNumThrowShapes = 24;
#endif
#ifdef SDF_ANIMATION
//whale size relative to its authored size in the scene's CSG file, scaled about SWIM_ORIGIN at load
constexpr float kWhaleScale = 0.6f;
#endif
class Scene
{ 
public:
    Scene(std::string filename);

    // Recomputes the camera values that depend on resolution, keeping the vertical FOV
    void setResolution(int width, int height);

    std::vector<MeshData> meshes;
    std::vector<MeshInstance> meshInstances;

    // NCHORTEK TODO: I dont think we need geoms anymore
    std::vector<Geom> geoms;
    std::vector<Material> materials;
    RenderState state;

    // Whether or not the scene contains SDF data
    bool hasSdf = false;
    bool hasCsg = false;

    glm::vec3 paddedAABBmin = glm::vec3(0.0);
    glm::vec3 paddedAABBmax = glm::vec3(0.0);
    
    int gpuRootIdx = -1;
    int nodeCount = -1;
    int animPrimIdx = -1; //primitive index of the animated sphere, -1 if none
    bool swim = false; //animate every primitive by its animGroup
    float swimScale = 1.0f; //whale size relative to its authored size
    glm::vec3 swimOrigin = glm::vec3(0.0f); //world position of the whale at rest
    bool fly = false; //fly from SWIM_ORIGIN to FLY_TO, then wrap
    glm::vec3 flyTo = glm::vec3(0.0f);
    float flyPeriod = 20.0f;  // seconds per pass

    std::vector<GPUNode> gpuNodeList;
    std::vector<Primitive> primitiveList;
    std::vector<BinaryOp> binaryOpList;

    std::vector<ThrowShape> throwShapes;
    int throwGroupOpIdx = -1; 
    
    std::vector<uint16_t> parents;
    std::vector<uint16_t> activeNodes;

    // The .bricks filepath (The JSON file contains a filepath relative to the scene
    // JSON's folder, but we store it here relative to the working directory)
    std::string sdfBricksPath;

    // The index of the SDF material in the Scene::materials vector
    uint32_t sdfMaterialIdx = 0;

private:
    static constexpr uint32_t kCubeMeshIndex = 0;
    static constexpr uint32_t kSphereMeshIndex = 1;
    static constexpr uint32_t kIcosphereSubdivisions = 4;


    void loadFromJSON(const std::string& jsonName);
};
