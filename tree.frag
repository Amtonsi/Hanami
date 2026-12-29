#version 330
uniform sampler2D atlas;
uniform int shadow;
in vec3 C;
in float rot,glyph,opacity;
flat in int kind;
out vec4 color;
void main(){
 vec2 a=vec2(gl_PointCoord.x,1.-gl_PointCoord.y)-.5;
 if(opacity<.005)discard;
 if(shadow==1){
    if(kind==1||kind==8||kind==7||length(a)>.50)discard;
    color=vec4(C*(kind==6?.12:.058),opacity*.967);
 }else{
    vec2 q=mat2(cos(rot),-sin(rot),sin(rot),cos(rot))*a+.5;
    if(any(greaterThan(abs(q-.5),vec2(.495))))discard;
    vec2 uv=(q+vec2(mod(glyph,16.),floor(glyph/16.)))/vec2(16.,8.);
    float i=texture(atlas,uv).r;
    if(i<.024)discard;
    color=vec4(C,clamp(1.46*i,0.,1.)*opacity);
 }
}
