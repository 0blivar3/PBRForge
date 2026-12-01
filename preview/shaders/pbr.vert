#version 330 core
layout(location=0) in vec3 aPosition;
layout(location=1) in vec3 aNormal;
layout(location=2) in vec2 aUV;
layout(location=3) in vec4 aTangent;
uniform mat4 uMVP;
uniform mat4 uModel;
out vec2 vUV;
out vec3 vWorldPos;
out mat3 vTBN;
void main() {
    vec3 N = normalize(mat3(uModel) * aNormal);
    vec3 T = normalize(mat3(uModel) * aTangent.xyz);
    T = normalize(T - dot(T, N) * N);
    vec3 B = normalize(cross(N, T)) * aTangent.w;
    vTBN = mat3(T, B, N);
    vec4 world = uModel * vec4(aPosition, 1.0);
    vWorldPos = world.xyz;
    vUV = aUV;
    gl_Position = uMVP * vec4(aPosition, 1.0);
}
