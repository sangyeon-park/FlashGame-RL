// CUDA port of the pinned gorisanson/pikachu-volleyball physics.js.
// Source commit/hash: assets/provenance.json. Frame order and integer arithmetic
// follow that reference, including asymmetric walls and the AI prediction rules.
// One thread owns a complete world. No host RNG or inter-world communication.
struct Player {
    int x,y,vy,diving,lying,state,frame,arm,delay,collision,bold,standby;
};
struct Ball {
    int x,y,vx,vy,px,py,ppx,ppy,power,expected,rotation,fine,punchX,punchY,punchR;
};
struct World {
    Player p[2]; Ball b;
    unsigned rng,resetRng;
    int previous[2],frames,ended,rallies,side,slot;
};
static_assert(sizeof(World)<=96*4,"World storage overflow");
__device__ int absolute(int x) {return x<0?-x:x;}
__device__ unsigned draw(unsigned &x) {x^=x<<13;x^=x>>17;x^=x<<5;return x;}
__device__ int random_int(World &w) {return draw(w.rng)>>17;}
__device__ int uniform(unsigned &rng,int n) {return ((unsigned long long)draw(rng)*n)>>32;}
__device__ int prediction(Ball b,bool power,int ix=0,int iy=0) {
    if(power) {
        b.vx=(absolute(ix)+1)*10*(b.x<216?1:-1);
        b.vy=absolute(b.vy)*iy*2;
    }
    for(int k=0;k<1000;k++) {
        int fx=b.x+b.vx;
        if(fx<20||fx>432)b.vx=-b.vx;
        if(b.y+b.vy<0)b.vy=1;
        if(absolute(b.x-216)<25&&b.y>176) {
            if(power||b.y<192) {if(b.vy>0)b.vy=-b.vy;}
            else b.vx=absolute(b.vx)*(b.x<216?-1:1);
        }
        b.y+=b.vy;
        if(b.y>252||k==999)break;
        b.x+=b.vx;b.vy++;
    }
    return b.x;
}
__device__ void computer(World &w,int s,int &ix,int &iy,int &power) {
    Player &p=w.p[s],&other=w.p[1-s];Ball &b=w.b;
    ix=iy=power=0;
    int expected=b.expected,left=s*216;
    if(absolute(b.x-p.x)>100&&absolute(b.vx)<p.bold+5) {
        if((b.expected<=left||b.expected>=s*432+216)&&p.standby==0)expected=left+108;
    }
    if(absolute(expected-p.x)>p.bold+8)ix=p.x<expected?1:-1;
    else if(random_int(w)%20==0)p.standby=random_int(w)%2;
    if(p.state==0) {
        if(absolute(b.vx)<p.bold+3&&absolute(b.x-p.x)<32&&b.y>-36&&b.y<10*p.bold+84&&b.vy>0)iy=-1;
        if(b.expected>left&&b.expected<left+216&&absolute(b.x-p.x)>p.bold*5+64&&b.x>left&&b.x<left+216&&b.y>174) {
            power=1;ix=p.x<b.x?1:-1;
        }
    } else if(p.state==1||p.state==2) {
        if(absolute(b.x-p.x)>8)ix=p.x<b.x?1:-1;
        if(absolute(b.x-p.x)<48&&absolute(b.y-p.y)<48) {
            bool reverse=random_int(w)%2!=0,found=false;
            for(int x=1;x>=0&&!found;x--)for(int j=0;j<3;j++) {
                int y=reverse?1-j:j-1;
                int landing=prediction(b,true,x,y);
                if((landing<=left||landing>=s*432+216)&&absolute(landing-other.x)>64) {
                    ix=x;iy=y;power=1;found=true;break;
                }
            }
            if(found&&absolute(other.x-p.x)<80&&iy!=-1)iy=-1;
        }
    }
}
__device__ bool ball_world(Ball &b) {
    b.ppx=b.px;b.ppy=b.py;b.px=b.x;b.py=b.y;
    b.fine+=b.vx/2;
    if(b.fine<0)b.fine+=50;else if(b.fine>50)b.fine-=50;
    b.rotation=b.fine/10;
    int fx=b.x+b.vx;
    if(fx<20||fx>432)b.vx=-b.vx;
    if(b.y+b.vy<0)b.vy=1;
    if(absolute(b.x-216)<25&&b.y>176) {
        if(b.y<=192) {if(b.vy>0)b.vy=-b.vy;}
        else b.vx=absolute(b.vx)*(b.x<216?-1:1);
    }
    int fy=b.y+b.vy;
    if(fy>252) {
        b.vy=-b.vy;b.punchX=b.x;b.y=252;b.punchR=20;b.punchY=272;return true;
    }
    b.y=fy;b.x+=b.vx;b.vy++;return false;
}
__device__ void move(Player &p,int s,int ix,int iy,int power) {
    if(p.state==4) {p.lying--;if(p.lying< -1)p.state=0;return;}
    int vx=p.state<5?(p.state<3?ix*6:p.diving*8):0;
    p.x+=vx;
    int low=s?248:32,high=s?400:184;
    if(p.x<low)p.x=low;else if(p.x>high)p.x=high;
    if(p.state<3&&iy==-1&&p.y==244) {p.vy=-16;p.state=1;p.frame=0;}
    p.y+=p.vy;
    if(p.y<244)p.vy++;
    else if(p.y>244) {
        p.vy=0;p.y=244;p.frame=0;
        if(p.state==3) {p.state=4;p.frame=0;p.lying=3;}else p.state=0;
    }
    if(power==1) {
        if(p.state==1) {p.delay=5;p.frame=0;p.state=2;}
        else if(p.state==0&&ix!=0) {p.state=3;p.frame=0;p.diving=ix;p.vy=-5;}
    }
    if(p.state==1)p.frame=(p.frame+1)%3;
    else if(p.state==2) {
        if(p.delay<1) {p.frame++;if(p.frame>4) {p.frame=0;p.state=1;}}
        else p.delay--;
    } else if(p.state==0) {
        p.delay++;
        if(p.delay>3) {
            p.delay=0;int f=p.frame+p.arm;
            if(f<0||f>4)p.arm=-p.arm;
            p.frame+=p.arm;
        }
    }
}
__device__ void hit(World &w,int s,int ix,int iy) {
    Player &p=w.p[s];Ball &b=w.b;
    bool collision=absolute(b.x-p.x)<=32&&absolute(b.y-p.y)<=32;
    if(collision&&!p.collision) {
        if(b.x<p.x)b.vx=-absolute(b.x-p.x)/3;
        else if(b.x>p.x)b.vx=absolute(b.x-p.x)/3;
        if(b.vx==0)b.vx=random_int(w)%3-1;
        b.vy=-absolute(b.vy);if(b.vy> -15)b.vy=-15;
        if(p.state==2) {
            b.vx=(absolute(ix)+1)*10*(b.x<216?1:-1);
            b.punchX=b.x;b.punchY=b.y;b.vy=absolute(b.vy)*iy*2;
            b.punchR=20;b.power=1;
        }else b.power=0;
        b.expected=prediction(b,false);
    }
    p.collision=collision;
}
__device__ void decode(int a,int &x,int &y,int &held) {
    const int xs[18]={0,0,0,1,-1,0,1,-1,1,-1,0,1,-1,0,1,-1,1,-1};
    const int ys[18]={0,0,-1,0,0,1,-1,-1,1,1,-1,0,0,1,-1,-1,1,1};
    x=xs[a];y=ys[a];held=(a==1||a>=10);
}
__device__ int mirror(int a) {
    const int table[18]={0,1,2,4,3,5,7,6,9,8,10,12,11,13,15,14,17,16};
    return a<0?a:table[a];
}
__device__ bool physics(World &w,int a0,int a1) {
    bool landed=ball_world(w.b);
    int xs[2],ys[2],powers[2],actions[2]={a0,a1};
    for(int s=0;s<2;s++) {
        int held=0;xs[s]=ys[s]=powers[s]=0;
        if(actions[s]>=0) {
            decode(actions[s],xs[s],ys[s],held);
            powers[s]=held&&!w.previous[s];w.previous[s]=held;
        }
        w.b.expected=prediction(w.b,false);
        if(actions[s]<0)computer(w,s,xs[s],ys[s],powers[s]);
        move(w.p[s],s,xs[s],ys[s],powers[s]);
        if(actions[s]<0)w.previous[s]=powers[s]!=0;
    }
    for(int s=0;s<2;s++)hit(w,s,xs[s],ys[s]);
    return landed;
}
__device__ void initialize(World &w,unsigned seed,int serve,int jitter,bool randomBall) {
    w.rng=seed?seed:1;
    for(int s=0;s<2;s++) {
        Player p={};p.x=s?396:36;p.y=244;p.arm=1;p.lying=-1;
        p.bold=random_int(w)%5;w.p[s]=p;w.previous[s]=0;
    }
    Ball b={};b.x=serve?376:56;b.vy=1;w.b=b;w.frames=w.ended=0;
    if(jitter==2) {
        w.b.x+=uniform(w.rng,25)-12;w.b.px=w.b.ppx=w.b.x;
        w.p[0].x=32+uniform(w.rng,9);w.p[1].x=392+uniform(w.rng,9);
    }else if(jitter) {
        w.p[0].x+=uniform(w.rng,25);w.p[1].x-=uniform(w.rng,25);
        w.b.x+=uniform(w.rng,17)-8;
    }
    if(randomBall) {
        w.b.x=20+uniform(w.rng,413);w.b.px=w.b.ppx=w.b.x;
        w.b.py=w.b.ppy=w.b.y;
    }
}
__device__ void new_rally(World &w,int id,int sideMode,int serveMode,int jitter,bool randomBall) {
    int count=w.rallies;
    w.side=sideMode==0?(count+id)%2:sideMode-1;
    int serve=serveMode==0?(count/2+id/2)%2:serveMode==1?uniform(w.resetRng,2):serveMode-2;
    unsigned seed=draw(w.resetRng);
    initialize(w,seed,serve,jitter,randomBall);w.rallies++;
}
__device__ void observe(const World &w,int side,float *out) {
    for(int j=0;j<2;j++) {
        int s=j?1-side:side;const Player &p=w.p[s];float *o=out+j*13;
        o[0]=p.x;o[1]=p.y;o[2]=p.vy;o[3]=p.diving;o[4]=p.lying;
        o[5]=p.frame;o[6]=p.delay;
        for(int k=0;k<5;k++)o[7+k]=p.state==k;
        o[12]=w.previous[s];
    }
    const Ball &b=w.b;
    out[26]=b.x;out[27]=b.y;out[28]=b.px;out[29]=b.py;
    out[30]=b.ppx;out[31]=b.ppy;out[32]=b.vx;out[33]=b.vy;out[34]=b.power;
}
__device__ void normalized(const World &w,int side,float *out) {
    const float low[35]={32,108,-16,-1,-2,0,0,0,0,0,0,0,0,32,108,-16,-1,-2,0,0,0,0,0,0,0,0,20,0,0,0,0,0,-20,-256,0};
    const float high[35]={400,244,16,1,3,4,5,1,1,1,1,1,1,400,244,16,1,3,4,5,1,1,1,1,1,1,432,252,432,252,432,252,20,256,1};
    observe(w,side,out);
    if(side) {
        out[0]=432-out[0];out[13]=432-out[13];out[26]=432-out[26];out[28]=432-out[28];out[30]=432-out[30];
        out[3]=-out[3];out[16]=-out[16];out[32]=-out[32];
    }
    for(int k=0;k<35;k++)out[k]=2*(out[k]-low[k])/(high[k]-low[k])-1;
    out[35]=side?1:-1;
}
extern "C" __global__ void read_worlds(int *storage,int n,int streams,float *obs,float *raw,float *otherObs){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;World &w=*(World*)(storage+i*96);
    observe(w,0,raw+i*70);observe(w,1,raw+i*70+35);
    for(int s=0;s<streams;s++)normalized(w,streams==2?s:w.side,obs+(i*streams+s)*36);
    normalized(w,1-w.side,otherObs+i*36);
}
extern "C" __global__ void reset_worlds(int *storage,int n,const long long *seeds,const long long *serves,
        int sideMode,int serveMode,int jitter,int randomBall,int streams,float *obs,float *raw,float *otherObs) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    World &w=*(World*)(storage+i*96);w=World{};
    w.resetRng=(unsigned)seeds[i]^0x9e3779b9U;if(!w.resetRng)w.resetRng=1;
    w.slot=-1;
    if(serves) {initialize(w,(unsigned)seeds[i],(int)serves[i],jitter,randomBall);w.rallies=1;w.side=sideMode==0?i%2:sideMode-1;}
    else new_rally(w,i,sideMode,serveMode,jitter,randomBall);
    for(int s=0;s<2;s++)observe(w,s,raw+(i*2+s)*35);
    for(int s=0;s<streams;s++)normalized(w,streams==2?s:w.side,obs+(i*streams+s)*36);
    normalized(w,1-w.side,otherObs+i*36);
}
extern "C" __global__ void step_worlds(int *storage,int n,const long long *actions,const long long *opponents,
        int streams,int physical,int limit,int autoreset,int sideMode,int serveMode,int jitter,int randomBall,
        float *obs,float *finalObs,float *raw,float *reward,bool *flags,long long *frames,int *events,float *otherObs) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    World &w=*(World*)(storage+i*96);
    int *event=events+i*4;
    if(w.ended) {event[3]=-2;return;}
    int a0,a1;
    if(physical) {a0=actions[i*2];a1=actions[i*2+1];}
    else if(streams==2) {a0=actions[i*2];a1=mirror((int)actions[i*2+1]);}
    else {
        int mine=actions[i],other=opponents[i];
        a0=w.side?other:mine;a1=mirror(w.side?mine:other);
    }
    if(a0< -1||a0>=18||a1< -1||a1>=18) {event[3]=-3;return;}
    bool landed=physics(w,a0,a1);w.frames++;
    bool timeout=!landed&&w.frames>=limit,done=landed||timeout;
    int winner=landed?(w.b.punchX<216):-1;
    w.ended=done;
    event[0]=landed;event[1]=timeout;event[2]=w.frames;event[3]=winner;
    for(int s=0;s<streams;s++) {
        int j=i*streams+s,side=streams==2?s:w.side;
        bool won=landed&&winner==side;
        reward[j]=landed?(won?1.f:-1.f):timeout?-1.f:0.f;
        flags[j*3]=done;flags[j*3+1]=won;flags[j*3+2]=timeout;frames[j]=w.frames;
        normalized(w,side,finalObs+j*36);
    }
    if(done&&autoreset)new_rally(w,i,sideMode,serveMode,jitter,randomBall);
    for(int s=0;s<2;s++)observe(w,s,raw+(i*2+s)*35);
    for(int s=0;s<streams;s++)normalized(w,streams==2?s:w.side,obs+(i*streams+s)*36);
    normalized(w,1-w.side,otherObs+i*36);
}
