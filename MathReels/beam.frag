#version 330
uniform sampler2D fresh,previous;
uniform float elapsed;
in vec2 uv;
out float luma;
void main(){
    float beam=texture(fresh,uv).r;
    float old=texture(previous,uv).r;
    // Energy decays with a 21 ms time constant.
    float tail=exp(-elapsed/.021);
    luma=min(beam+min(old,2.4)*tail,48.);
}

