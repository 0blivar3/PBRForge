#version 330 core
in vec2 vUV;
in vec3 vWorldPos;
in mat3 vTBN;
out vec4 FragColor;
uniform sampler2D uAlbedo;
uniform sampler2D uNormal;
uniform sampler2D uRoughness;
uniform sampler2D uMetallic;
uniform sampler2D uAO;
uniform int uHasNormal;
uniform int uHasRoughness;
uniform int uHasMetallic;
uniform int uHasAO;
uniform int uHasAlpha;
uniform float uNormalStrength;
uniform float uNormalYSign;
uniform float uRoughnessValue;
uniform float uMetallicValue;
uniform float uAOIntensity;
uniform float uOpacity;
uniform float uTiling;
uniform vec3 uLightDirection;
uniform vec3 uLightColor;
uniform vec3 uAmbientColor;
uniform vec3 uCameraPosition;
uniform int uDisplayMode;
const float PI = 3.14159265359;
float distributionGGX(vec3 N, vec3 H, float rough) {
    float a = rough * rough, a2 = a * a;
    float nh = max(dot(N,H),0.0), d = nh*nh*(a2-1.0)+1.0;
    return a2 / max(PI*d*d, 0.0001);
}
float geometrySchlick(float nv, float rough) {
    float r = rough + 1.0, k = r*r/8.0;
    return nv / max(nv*(1.0-k)+k, 0.0001);
}
vec3 fresnelSchlick(float cosTheta, vec3 F0) {
    return F0 + (1.0-F0)*pow(clamp(1.0-cosTheta,0.0,1.0),5.0);
}
void main() {
    vec2 uv = vUV * uTiling;
    vec4 base = texture(uAlbedo, uv);
    float rough = uHasRoughness == 1 ? texture(uRoughness,uv).r : uRoughnessValue;
    float metal = uHasMetallic == 1 ? texture(uMetallic,uv).r : uMetallicValue;
    float ao = uHasAO == 1 ? mix(1.0,texture(uAO,uv).r,uAOIntensity) : 1.0;
    vec3 N = normalize(vTBN[2]);
    if (uHasNormal == 1) {
        vec3 mapN = texture(uNormal,uv).xyz * 2.0 - 1.0;
        mapN.xy *= uNormalStrength;
        mapN.y *= uNormalYSign;
        N = normalize(vTBN * normalize(mapN));
    }
    vec3 V = normalize(uCameraPosition-vWorldPos);
    vec3 L = normalize(-uLightDirection);
    vec3 H = normalize(V+L);
    float nv=max(dot(N,V),0.0), nl=max(dot(N,L),0.0);
    rough=clamp(rough,0.045,1.0); metal=clamp(metal,0.0,1.0);
    vec3 F0=mix(vec3(0.04),base.rgb,metal);
    vec3 F=fresnelSchlick(max(dot(H,V),0.0),F0);
    float D=distributionGGX(N,H,rough);
    float G=geometrySchlick(nv,rough)*geometrySchlick(nl,rough);
    vec3 spec=(D*G*F)/max(4.0*nv*nl,0.001);
    vec3 kd=(1.0-F)*(1.0-metal);
    vec3 direct=(kd*base.rgb/PI+spec)*uLightColor*nl;
    vec3 color=(uAmbientColor*base.rgb*ao+direct);
    if(uDisplayMode==0) {
        color = color / (color + vec3(1.0));
        color = pow(max(color, vec3(0.0)), vec3(1.0/2.2));
    }
    if(uDisplayMode==1) color=vec3(rough);
    if(uDisplayMode==2) color=vec3(metal);
    if(uDisplayMode==3) color=vec3(ao);
    if(uDisplayMode==4) color=normalize(N)*0.5+0.5;
    float alpha=(uHasAlpha==1 ? base.a : 1.0)*uOpacity;
    FragColor=vec4(color,alpha);
}
