#version 330
in vec2 uv;
uniform sampler2D src;
uniform float radius,negative;
out float color;
float energy(float layer){
    return textureLod(src,uv,layer).r;
}
void main(){
    vec2 p=(uv-.5)*vec2(1080.,1308.);
    float core=energy(0.)+.13*energy(1.);
    float aura=.19*log(1.+energy(3.))+.12*log(1.+energy(5.));
    aura+=.073*log(1.+energy(7.));
    float intensity=1.-exp(-core-aura);
    float edge=smoothstep(radius-3.,radius+3.,length(p));
    float invert=mix(negative,1.-negative,edge);
    color=mix(intensity,1.-intensity,invert);
}
