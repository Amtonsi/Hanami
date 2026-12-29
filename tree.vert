#version 330
in vec4 pos,ink,cue,root,bud;
uniform float T;
uniform int shadow,night;
out vec3 C;
out float rot,glyph,opacity;
flat out int kind;
void main(){
 int k=int(cue.y);
 kind=k;
 float seed=cue.z,age=T-cue.x,ext=cue.w;
 vec3 p=pos.xyz;
 float s=pos.w;
 C=ink.rgb;
 rot=ink.a;
 glyph=floor(127.99*seed);
 opacity=smoothstep(-.22,.23,age);
 if(age<-.26 || (night==1 && k<5) || (night==0 && k==9)){
    gl_Position=vec4(3);gl_PointSize=1.;return;
 }
 if(k==1){
    p.y+=T*2.9;
    C*=1.09+.06*sin(.045*p.y+T);
 }else if(k==2){
    p.x+=T*1.9; opacity*=.58*(1.-smoothstep(.35,1.,abs(ext)));
 }else if(k==4){
    p.x+=root.w*ext*ext*(.133*sin(T*1.85+root.x*.012+root.y*.021)+.055*sin(T*3.4+root.x*.033)+.09);
 }else if(k==5 || k==6){
    float phase=p.y*.005+p.x*.003;
    float bend=clamp((1125.-p.y)/780.,0.,1.);
    vec2 wind=vec2(13.*sin(.94*T+phase)+5.*sin(1.71*T+p.x*.01),5.*sin(T*.85+p.x*.009))*bend*bend;
    if(k==6){
        float u=smoothstep(.05,2.31,age);
        p=mix(root.xyz,p,.1+.9*u);
        s*=.48+.52*u;
        C*=.66+.34*u;
        rot+=.19*sin(T*2.6+phase)+1.2*(1.-u);
        float a=max(0.,T-ext);
        float dt=min(root.w,a);
        float f=dt/root.w;
        float turn=seed*161.;
        p.xy+=wind*(1.-smoothstep(0.,.58,a));
        p.x+=bud.y*f+sin(f*3.14159)*(41.*sin(turn+dt*2.3)+36.*cos(dt*.88));
        p.y=mix(p.y,bud.x,pow(f,1.31))+sin(f*3.14159)*27.*sin(4.*dt+turn);
        p.z=mix(p.z,260.+seed*53.,smoothstep(0.,1.6,a));
        rot+=dt*(seed-.46)*7.;
        C=mix(C,vec3(1.2,.14+.38*seed,.53+.26*seed),smoothstep(0.,1.,a)*(.99-.11*f));
        s*=1.+.21*smoothstep(.0,1.5,a);
        if(a>0.)C*=1.22;
        if(a>0.)s*=.81+.19*cos(4.6*dt+turn);
    }else {
        p.xy+=wind;
        C*=1.24-.23*smoothstep(691.,947.,p.y);
        C*=1.-.86*smoothstep(10.,15.,T)*(1.-smoothstep(750.,886.,p.y));
    }
    float dispersed=1.-smoothstep(-.23,.48,age);
    if(k==5)dispersed*=.08+.22*smoothstep(3.,28.,ext);
    p+=vec3(78.*sin(450.*seed+T*2.6),164.*(seed-.35),30.*cos(seed*41.))*dispersed;
    rot+=5.*dispersed; if(shadow==1 && dispersed>.17)opacity=0.;
    opacity*=1.-.54*dispersed;
    C*=.97+.08*sin(T*2.65+seed*91.);
 }
 if(shadow==1){
    s*=.82;
    p.z-=k==6?2.6:4.;
 }
 gl_PointSize=max(s,1.);
 gl_Position=vec4(p.xy/vec2(540.,654.)-1.,-p.z/1500.,1.);
}
