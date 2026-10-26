// Kernel interface. Each world owns physical and AI RNG state independently.
struct DWorld {
    DPlayer p[2];DBall b;
    double rng,aiRng,resetRng,rallies,frames,ended,side,profile,previous[2];
};
static_assert(sizeof(DWorld)==96*8,"DuckLL world ABI changed");
__device__ DCtx context(DWorld &w){
    const int caps[13][9]={
        {0,0,0,0,0,0,1,10,0},{0,0,0,0,0,0,0,10,0},
        {0,0,0,1,0,0,0,8,1},{0,0,1,1,1,0,0,8,3},
        {0,0,1,1,1,0,0,4,2},{0,0,1,1,1,0,0,4,1},
        {0,0,1,1,1,0,1,1,4},{0,0,1,1,0,1,0,1,4},
        {0,0,1,1,1,0,0,1,3},{0,1,1,1,1,0,0,0,2},
        {0,1,1,1,1,0,0,0,4},{1,1,1,1,1,0,0,0,4},
        {1,0,1,1,1,0,0,1,3}};
    const int *c=caps[(int)w.profile];
    return DCtx{w.rng,w.aiRng,Capability{(bool)c[0],(bool)c[1],(bool)c[2],(bool)c[3],(bool)c[4],(bool)c[5],(bool)c[6]},(double)c[7],(double)c[8]};
}
__device__ void serve_move(DCtx &ctx,Serve &s,DPlayer &player,DBall &,DPlayer &,DInput &u){
    if(s.framesLeft==0){
        int phase=s.phase,skill=s.usingFullSkill,a=0,f=-1000;
        if(!ctx.capability.serve){if(phase<3){a=noserve[0][phase][0];f=noserve[0][phase][1];}}
        else if(!s.isPlayer2&&skill>=0){if(phase<player1FormulaLength[skill]){a=player1Formula[skill][phase][0];f=player1Formula[skill][phase][1];}}
        else if(s.isPlayer2&&skill>=0){if(phase<player2FormulaLength[skill]){a=player2Formula[skill][phase][0];f=player2Formula[skill][phase][1];}}
        else {a=s.action;f=s.framesLeft;}
        s.action=a;s.framesLeft=f;s.phase++;
    }
    s.framesLeft--;
    int a=s.action;
    if(a==1)u.xDirection=1;
    else if(a==2){u.xDirection=1;u.yDirection=-1;}
    else if(a==16){u.xDirection=1;u.yDirection=1;u.powerHit=1;}
    else if(a==9){u.xDirection=1;u.powerHit=1;}
    else if(a==15){u.yDirection=1;u.powerHit=1;}
    else if(a==11){u.yDirection=-1;u.powerHit=1;}
    else if(a==10){u.xDirection=1;u.yDirection=-1;u.powerHit=1;}
    else if(a==5)u.xDirection=-1;
    if(s.isPlayer2)u.xDirection=-u.xDirection;
}
__device__ int duniform(double &rng,int n){return ((unsigned long long)ddraw(rng)*n)>>32;}
__device__ void initialize_duck(DWorld &w,unsigned seed,int side,int serve,int profile,int jitter){
    w.rng=seed?seed:1;unsigned ai=seed^0x9e3779b9U;w.aiRng=ai?ai:1;
    w.side=side;w.profile=profile;DCtx ctx=context(w);
    for(int s=0;s<2;s++){
        DPlayer p={};p.isPlayer2=s;p.isComputer=s!=side;p.x=s?396:36;p.y=244;
        p.normalStatusArmSwingDirection=1;p.computerBoldness=(int)rand(ctx)%5;
        p.serve.isPlayer2=s;p.serve.usingFullSkill=duniform(ctx.aiRng,s?8:10);
        p.lyingDownDurationLeft=-1;p.goodtime=p.secondattack=-1;
        w.p[s]=p;w.previous[s]=0;
    }
    w.b=DBall{};w.b.x=serve?376:56;w.b.yVelocity=1;w.b.isPlayer2Serve=serve;
    w.frames=w.ended=0;
    if(jitter){
        w.b.x+=duniform(w.rng,25)-12;w.b.previousX=w.b.previousPreviousX=w.b.x;
        w.p[0].x=32+duniform(w.rng,9);w.p[1].x=392+duniform(w.rng,9);
    }
}
__device__ void reset_duck(DWorld &w,int id,int profile,int jitter){
    int side=w.side,serve=((int)w.rallies+id)%2;unsigned seed=ddraw(w.resetRng);
    initialize_duck(w,seed,side,serve,profile,jitter);w.rallies++;
}
__device__ bool step_duck(DWorld &w,int a0,int a1){
    DCtx ctx=context(w);DInput in[2]={};int acts[2]={a0,a1};
    const int xs[18]={0,0,0,1,-1,0,1,-1,1,-1,0,1,-1,0,1,-1,1,-1};
    const int ys[18]={0,0,-1,0,0,1,-1,-1,1,1,-1,0,0,1,-1,-1,1,1};
    for(int s=0;s<2;s++)if(acts[s]>=0){int a=acts[s],held=a==1||a>=10;in[s]=DInput{(double)xs[a],(double)ys[a],(double)(held&&!w.previous[s])};w.previous[s]=held;}
    bool landed=processCollisionBetweenBallAndWorldAndSetBallPosition(ctx,w.b);
    calculateExpectedLandingPointXFor(ctx,w.b);
    for(int s=0;s<2;s++){
        processPlayerMovementAndSetPlayerPosition(ctx,w.p[s],in[s],w.p[1-s],w.b);
        if(acts[s]<0)w.previous[s]=in[s].powerHit!=0;
    }
    for(int s=0;s<2;s++){
        bool hit=isCollisionBetweenBallAndPlayerHappened(ctx,w.b,w.p[s].x,w.p[s].y);
        if(hit&&!w.p[s].isCollisionWithBallHappened)processCollisionBetweenBallAndPlayer(ctx,w.b,w.p[s].x,in[s],w.p[s].state);
        w.p[s].isCollisionWithBallHappened=hit;
    }
    return landed;
}
__device__ void observe_duck(const DWorld &w,int side,float *out,bool normalize){
    for(int j=0;j<2;j++){
        int s=j?1-side:side;const DPlayer &p=w.p[s];float *o=out+j*13;
        o[0]=p.x;o[1]=p.y;o[2]=p.yVelocity;o[3]=p.divingDirection;o[4]=p.lyingDownDurationLeft;
        o[5]=p.frameNumber;o[6]=p.delayBeforeNextFrame;
        for(int k=0;k<5;k++)o[7+k]=p.state==k;o[12]=w.previous[s];
    }
    const DBall &b=w.b;
    out[26]=b.x;out[27]=b.y;out[28]=b.previousX;out[29]=b.previousY;
    out[30]=b.previousPreviousX;out[31]=b.previousPreviousY;out[32]=b.xVelocity;out[33]=b.yVelocity;out[34]=b.isPowerHit;
    if(!normalize)return;
    const float lo[35]={32,108,-16,-1,-2,0,0,0,0,0,0,0,0,32,108,-16,-1,-2,0,0,0,0,0,0,0,0,20,0,0,0,0,0,-20,-256,0};
    const float hi[35]={400,244,16,1,3,4,5,1,1,1,1,1,1,400,244,16,1,3,4,5,1,1,1,1,1,1,432,252,432,252,432,252,20,256,1};
    if(side){out[0]=432-out[0];out[13]=432-out[13];out[26]=432-out[26];out[28]=432-out[28];out[30]=432-out[30];out[3]=-out[3];out[16]=-out[16];out[32]=-out[32];}
    for(int k=0;k<35;k++)out[k]=2*(out[k]-lo[k])/(hi[k]-lo[k])-1;out[35]=side?1:-1;
}
extern "C" __global__ void duck_reset(double *storage,int n,const long long *seeds,const long long *serves,const long long *profiles,int side,int jitter,float *obs,float *raw){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    DWorld &w=*(DWorld*)(storage+i*96);w=DWorld{};
    w.resetRng=(unsigned)seeds[i]^0x9e3779b9U;if(!w.resetRng)w.resetRng=1;
    initialize_duck(w,(unsigned)seeds[i],side,serves?(int)serves[i]:i%2,profiles[i],jitter);w.rallies=1;
    observe_duck(w,side,obs+i*36,true);observe_duck(w,side,raw+i*35,false);
}
extern "C" __global__ void duck_step(double *storage,int n,const long long *actions,const long long *profiles,int limit,int autoreset,int jitter,int physical,float *obs,float *finalObs,float *raw,float *reward,bool *flags,long long *frames,int *event){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;DWorld &w=*(DWorld*)(storage+i*96);
    if(w.ended){asm("trap;");return;}
    int a0=-1,a1=-1;
    const int mirror[18]={0,1,2,4,3,5,7,6,9,8,10,12,11,13,15,14,17,16};
    if(physical){a0=actions[i*2];a1=actions[i*2+1];}
    else {int a=actions[i];if(w.side)a1=mirror[a];else a0=a;}
    bool landed=step_duck(w,a0,a1);w.frames++;
    bool timeout=!landed&&w.frames>=limit,done=landed||timeout;int winner=landed?(w.b.punchEffectX<216):-1;
    w.ended=done;bool won=landed&&winner==w.side;
    reward[i]=landed?(won?1:-1):timeout?-1:0;
    flags[i*3]=done;flags[i*3+1]=won;flags[i*3+2]=timeout;frames[i]=w.frames;
    event[i*4]=landed;event[i*4+1]=timeout;event[i*4+2]=w.frames;event[i*4+3]=winner;
    observe_duck(w,w.side,finalObs+i*36,true);
    if(done&&autoreset)reset_duck(w,i,profiles[i],jitter);
    observe_duck(w,w.side,obs+i*36,true);observe_duck(w,w.side,raw+i*35,false);
}

// Full-match new-round path: preserve player AI memory, both RNG streams,
// ball animation/history fields and the ServeMachine instance, as upstream does.
__device__ void match_new_round(DWorld &w,int serve){
    DCtx ctx=context(w);
    for(int s=0;s<2;s++){
        DPlayer &p=w.p[s];p.x=s?396:36;p.y=244;p.yVelocity=0;
        p.isCollisionWithBallHappened=0;p.state=0;p.frameNumber=0;
        p.normalStatusArmSwingDirection=1;p.delayBeforeNextFrame=0;
        p.computerBoldness=(int)rand(ctx)%5;
        p.serve.usingFullSkill=duniform(ctx.aiRng,s?8:10);p.serve.framesLeft=0;p.serve.phase=0;
        p.tactics=0;p.goodtime=-1;p.attackX=0;p.direction=0;p.fancy=0;
        p.secondattack=-1;p.secondX=0;p.secondjump=0;w.previous[s]=0;
    }
    DBall &b=w.b;b.x=serve?376:56;b.y=0;b.xVelocity=0;b.yVelocity=1;
    b.punchEffectRadius=0;b.isPowerHit=0;b.frame=0;b.isPlayer2Serve=serve;
    w.frames=w.ended=0;
}
// stats: scoresL,scoresR,totalFrames,rallies,done,timeout,winner,rallyFrames.
extern "C" __global__ void duck_match_reset(double *storage,int *stats,int n,const long long *seeds,const long long *serves,const long long *profiles,int side,float *obs,float *raw){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    DWorld &w=*(DWorld*)(storage+i*96);w=DWorld{};
    initialize_duck(w,(unsigned)seeds[i],side,serves[i],profiles[i],0);w.rallies=0;
    int *s=stats+i*8;for(int j=0;j<8;j++)s[j]=0;s[6]=-1;
    observe_duck(w,side,obs+i*36,true);observe_duck(w,side,raw+i*35,false);
}
extern "C" __global__ void duck_match_step(double *storage,int *stats,int n,const long long *actions,int limit,int winningScore,float *obs,float *raw){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    DWorld &w=*(DWorld*)(storage+i*96);int *s=stats+i*8;
    if(!s[4]){
        const int mirror[18]={0,1,2,4,3,5,7,6,9,8,10,12,11,13,15,14,17,16};
        int a=actions[i],a0=w.side?-1:a,a1=w.side?mirror[a]:-1;
        bool landed=step_duck(w,a0,a1);w.frames++;s[2]++;s[7]++;
        if(landed){
            int winner=w.b.punchEffectX<216;s[winner]++;s[3]++;w.rallies++;
            if(s[winner]>=winningScore){s[4]=1;s[6]=winner;w.ended=1;}
            else {match_new_round(w,winner);s[7]=0;}
        }else if(limit>0&&s[7]>=limit){s[4]=1;s[5]=1;w.ended=1;}
    }
    observe_duck(w,w.side,obs+i*36,true);observe_duck(w,w.side,raw+i*35,false);
}

// Evaluation-only heuristic: identical observable-state/action sequences recur
// at least4times with no point. Sample every4frames, periods up to4096frames.
// Require at least256frames of recurrence; do not impose a general rally cap.
extern "C" __global__ void duck_match_repetition(double *storage,int *stats,int n,
        const float *raw,const long long *actions,float *history,int *periods,int *repeats){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    int *s=stats+i*8;if(s[4]||s[7]==0)return;
    const int capacity=4096,width=36;
    int samples=(s[7]+3)/4,current=(samples-1)%capacity;
    float *h=history+i*capacity*width;
    for(int k=0;k<35;k++)h[current*width+k]=raw[i*35+k];
    h[current*width+35]=(float)actions[i];
    if(s[7]<256)return;
    int maximum=samples/4;if(maximum>1024)maximum=1024;
    for(int p=1;p<=maximum;p++){
        int span=4*p;if(span<64)span=64;if(span>samples)continue;
        int previous=(current-p+capacity)%capacity;bool same=true;
        for(int k=0;k<width;k++)if(h[current*width+k]!=h[previous*width+k]){same=false;break;}
        if(!same)continue;
        for(int back=1;back<span-p&&same;back++){
            int a=(current-back+capacity)%capacity,b=(current-back-p+capacity)%capacity;
            for(int k=0;k<width;k++)if(h[a*width+k]!=h[b*width+k]){same=false;break;}
        }
        if(same){
            s[4]=1;s[5]=1;((DWorld*)(storage+i*96))->ended=1;
            periods[i]=p*4;repeats[i]=span/p;return;
        }
    }
}
