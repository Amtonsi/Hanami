#version 330
uniform float T;
in vec2 uv;
out vec4 color;
void main(){
 vec2 xy=uv*vec2(1080.,1308.);
 float d=length(xy-vec2(747.,355.+2.9*T));
 vec3 c=vec3(.003,.001,.012)+vec3(.045,.002,.007)*exp(-abs(d-308.)/85.);

 c*=smoothstep(-.2,1.,T);
 c+=vec3(.085,.009,.031)*exp(-abs(xy.y-936.)/108.);
 color=vec4(c,1.);
}
