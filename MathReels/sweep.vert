#version 330
in vec3 point;
out float energy;
uniform float gain;
void main(){
    vec2 q=point.xy*vec2(1045./1080.,-1045./1308.);
    q.y+=.035;
    gl_Position=vec4(q,0.,1.);
    gl_PointSize=4.7;
    energy=point.z*gain;
}
