#version 330
uniform float T;
uniform sampler2D frame;
in vec2 uv;
out vec4 color;
void main(){
 vec3 c=textureLod(frame,uv,0.).rgb;
 vec3 soft=textureLod(frame,uv,2.1).rgb;
 vec3 aura=textureLod(frame,uv,4.25).rgb;
 vec3 haze=textureLod(frame,uv,6.).rgb;
 vec3 x=c*1.06+soft*.37+aura*.38+haze*.32;
 x=mix(x,1.-.19*exp(-max(x-.81,0.)*5.),step(.81,x));
 x*=1.-.24*pow(length(uv-.5)*1.5,3.);
 x*=.94+.02*sin(T*.6);
 color=vec4(x,1.);
}
