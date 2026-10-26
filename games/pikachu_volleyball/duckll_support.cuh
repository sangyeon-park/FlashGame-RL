// Hand-written storage and lazy predictions for the pinned DuckLL CUDA port.
// JavaScript uses IEEE754 doubles. No fast-math and no contraction are enabled.
__device__ double dabs(double x){return x<0?-x:x;}
__device__ double dmin(double x,double y){return x<y?x:y;}
__device__ double dmax(double x,double y){return x>y?x:y;}
__device__ double dmod(double x,double y){return x-(long long)(x/y)*y;}
__device__ unsigned ddraw(double &v){unsigned x=(unsigned)v;x^=x<<13;x^=x>>17;x^=x<<5;v=x;return x;}
const double GROUND_WIDTH=432,GROUND_HALF_WIDTH=216,PLAYER_LENGTH=64,
    PLAYER_HALF_LENGTH=32,PLAYER_TOUCHING_GROUND_Y_COORD=244,BALL_RADIUS=20,
    BALL_TOUCHING_GROUND_Y_COORD=252,NET_PILLAR_HALF_WIDTH=25,
    NET_PILLAR_TOP_TOP_Y_COORD=176,NET_PILLAR_TOP_BOTTOM_Y_COORD=192;
struct Point {double x,y,xVelocity,yVelocity;};
// A prediction step records the terminal y but does not advance x on landing.
__device__ bool path_step(Point &p,bool limit=false){
    double fx=p.x+p.xVelocity;
    if(fx<20||fx>432)p.xVelocity=-p.xVelocity;
    if(p.y+p.yVelocity<0)p.yVelocity=1;
    if(dabs(p.x-216)<25&&p.y>176){
        if(p.y<=192){if(p.yVelocity>0)p.yVelocity=-p.yVelocity;}
        else p.xVelocity=dabs(p.xVelocity)*(p.x<216?-1:1);
    }
    p.y+=p.yVelocity;
    if(p.y>252||limit)return true;
    p.x+=p.xVelocity;p.yVelocity++;return false;
}
struct Trajectory {
    Point initial,last;double length;
    __device__ Trajectory(Point p,int direct):initial(p),length(0){
        initial.yVelocity=-dmax(dabs(p.yVelocity),15);
        initial.xVelocity=(direct%2+1)*10*(p.x<216?1:-1);
        initial.yVelocity=dabs(initial.yVelocity)*(direct/2-1)*2;
        last=initial;
        for(int k=0;k<1000;k++){
            // The upstream loop also breaks at1000 before the x advance.
            bool end=path_step(last,k==999);length=k+1;if(end)break;
        }
    }
    __device__ Point operator[](int i)const{
        if(i<0||i>=(int)length){asm("trap;");return Point{};}
        if(i==(int)length-1)return last;
        Point p=initial;for(int k=0;k<=i;k++)path_step(p);return p;
    }
};
struct PredictSet {Point initial;__device__ Trajectory operator[](int d)const{return Trajectory(initial,d);}};
struct PathPoint:Point {PredictSet predict;};
struct Path {
    Point initial;double length;
    __device__ PathPoint operator[](int i)const{
        if(i<0||i>=(int)length){asm("trap;");return PathPoint{};}
        Point p=initial,predictPoint=initial;
        for(int k=0;k<i;k++){path_step(p);if(k<33)predictPoint=p;}
        PathPoint out;static_cast<Point&>(out)=p;out.predict.initial=predictPoint;return out;
    }
};
struct Serve {double isPlayer2,usingFullSkill,framesLeft,phase,action;};
struct DPlayer {
    double isPlayer2,isComputer,divingDirection,lyingDownDurationLeft,isWinner,gameEnded,
        computerWhereToStandBy,tactics,goodtime,attackX,direction,fancy,secondattack,
        secondX,secondjump,juke,cooldown,frontfram,x,y,yVelocity,isCollisionWithBallHappened,
        state,frameNumber,normalStatusArmSwingDirection,delayBeforeNextFrame,computerBoldness;
    Serve serve;
};
struct DBall:Point {
    double expectedLandingPointX,rotation,fineRotation,punchEffectX,punchEffectY,
        previousX,previousPreviousX,previousY,previousPreviousY,punchEffectRadius,
        isPowerHit,frame,isPlayer2Serve;
    Path path;
};
struct DInput {double xDirection,yDirection,powerHit;};
struct Capability {bool serve,fancy,block,diving,anti_block,early_ball,jump;};
struct DCtx {double &rng,&aiRng;Capability capability;double delay,defense;};
__device__ double rand(DCtx &ctx){return ddraw(ctx.rng)>>17;}
__device__ double true_rand(DCtx &ctx){return ddraw(ctx.aiRng)>>17;}
__device__ void serve_move(DCtx &,Serve &,DPlayer &,DBall &,DPlayer &,DInput &);
__device__ void calculateExpectedLandingPointXFor(DCtx &,DBall &b){
    b.path.initial=Point{b.x,b.y,b.xVelocity,b.yVelocity};
    Point p=b.path.initial;b.path.length=1;
    for(int k=0;k<1000;k++){
        bool end=path_step(p,k==999);
        if(end||k==999)break;
        b.path.length++;
    }
    b.expectedLandingPointX=p.x;
}
