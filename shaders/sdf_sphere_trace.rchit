#version 460
#extension GL_EXT_ray_tracing : require
#extension GL_GOOGLE_include_directive : require

#include "gpu/shared.h"
#include "common.glsl"
#include "pruning/csg_eval.glsl"

// This shader will fill the payload for hits reported by our baseline sphere tracer
// intersection shader. Sphere tracer shader logic is adapted from Barbier et al 2025's
// Lipschitz Pruning base code.
layout(location = 0) rayPayloadInEXT IntersectionInfo payload;

layout(push_constant, scalar) uniform PushConstantBlock
{
    PushConstants pc;
};

void main()
{
    SceneAddresses sceneAddresses = SceneAddressesBuffer(pc.sceneAddr).deviceAddresses;
    SdfSceneAddresses sdfAddresses = SdfSceneAddressesBuffer(sceneAddresses.sdfAddr).sdfDeviceAddresses;

    vec3 worldPos = gl_WorldRayOriginEXT + gl_WorldRayDirectionEXT * gl_HitTEXT;

    // If the normal can't be computed from the CSG gradient, set it to point
    // back towards the camera
    vec3 worldNor = vec3(0.0);
    if (!computeCsgNormal(worldPos, sdfAddresses, worldNor))
    {
        worldNor = -gl_WorldRayDirectionEXT;
    }

    payload.worldPos = worldPos;
    payload.worldShadingNor = worldNor;
    payload.worldGeometricNor = worldNor;
    payload.uv = vec2(0.0);
    payload.materialIndex = gl_InstanceCustomIndexEXT;
    payload.primitiveId = gl_PrimitiveID;
    payload.albedo = computeCsgAlbedo(worldPos, sdfAddresses);
    payload.t = gl_HitTEXT;
}