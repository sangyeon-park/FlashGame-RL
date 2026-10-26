// Generated from DuckLL/pikachu-volleyball commit21e32c13becec2a55fe24082d8720667b894cd76.
// Source SHA256 32e96c1b2804b56b074e002579e1f1b243964b004b93366007b6184121787f4f. Do not edit; see tools/benchmark/generate_duckll_cuda.py.

__device__ __constant__ int player1Formula[10][6][2]={{{1,1},{0,20},{1,26},{2,4},{16,1},{0,0}},{{1,1},{0,20},{1,30},{2,1},{9,2},{0,0}},{{1,1},{0,20},{1,11},{2,15},{15,1},{16,4}},{{1,1},{0,20},{1,11},{2,15},{9,1},{0,0}},{{1,1},{0,20},{1,31},{10,3},{0,16},{15,5}},{{1,1},{0,20},{1,31},{10,3},{0,16},{11,1}},{{1,1},{0,20},{1,31},{10,3},{0,16},{9,1}},{{1,1},{0,20},{1,31},{10,3},{0,16},{5,1}},{{1,7},{0,14},{1,11},{2,15},{15,5},{0,0}},{{1,7},{0,14},{1,11},{2,15},{9,1},{0,0}}};
__device__ __constant__ int player1FormulaLength[10]={5,5,6,5,6,6,6,6,5,5};
__device__ __constant__ int player2Formula[8][6][2]={{{1,1},{0,20},{1,26},{2,4},{16,1},{0,0}},{{1,1},{0,20},{1,30},{2,1},{9,2},{0,0}},{{1,1},{0,20},{1,11},{2,15},{15,1},{16,4}},{{1,1},{0,20},{1,11},{2,15},{9,1},{0,0}},{{1,1},{0,20},{1,31},{10,3},{0,16},{15,5}},{{1,1},{0,20},{1,31},{10,3},{0,16},{9,1}},{{1,7},{0,14},{1,11},{2,2},{0,13},{16,5}},{{1,7},{0,14},{1,11},{2,2},{0,13},{9,1}}};
__device__ __constant__ int player2FormulaLength[8]={5,5,6,5,6,6,6,6};
__device__ __constant__ int noserve[1][6][2]={{{2,1},{0,11},{10,1},{0,0},{0,0},{0,0}}};
__device__ __constant__ int noserveLength[1]={3};
__device__ bool isCollisionBetweenBallAndPlayerHappened(DCtx &ctx ,DBall &ball,double playerX,double playerY);
__device__ bool processCollisionBetweenBallAndWorldAndSetBallPosition(DCtx &ctx ,DBall &ball);
__device__ void processPlayerMovementAndSetPlayerPosition(DCtx &ctx ,DPlayer &player,DInput &userInput,DPlayer &theOtherPlayer,DBall &ball);
__device__ void processGameEndFrameFor(DCtx &ctx ,DPlayer &player);
__device__ void processCollisionBetweenBallAndPlayer(DCtx &ctx ,DBall &ball,double playerX,DInput &userInput,double playerState);
__device__ double playerYpredictNow(DCtx &ctx ,DPlayer &player,double frame);
__device__ double playerYpredictLoopJump(DCtx &ctx ,DPlayer &player,double frame);
__device__ double otherPlayerYpredictBeforeMove(DCtx &ctx ,DPlayer &otherPlayer,double frame);
__device__ double otherPlayerYpredictAfterMove(DCtx &ctx ,DPlayer &otherPlayer,double frame);
__device__ double otherPlayerYpredictByEngineOrder(DCtx &ctx ,DPlayer &otherPlayer,double frame);
__device__ bool sameside(DCtx &ctx ,DPlayer &player,double ballX);
__device__ bool samesideloss(DCtx &ctx ,DPlayer &player,double ballX);
__device__ bool isBallComingFromBackForPlayer(DCtx &ctx ,DPlayer &player,double xVelocity);
__device__ bool isBallComingFromFrontForPlayer(DCtx &ctx ,DPlayer &player,double xVelocity);
__device__ bool isTargetInFrontOfOriginForPlayer(DCtx &ctx ,DPlayer &player,double originX,double targetX);
__device__ bool areBallAndExpectedLandingOnSameSideOfPlayer(DCtx &ctx ,DPlayer &player,double ballX,double expectedX);
__device__ bool canblockOtherPlayer(DCtx &ctx ,DPlayer &otherPlayer,const Trajectory &predict);
__device__ bool cantouchSelf(DCtx &ctx ,DPlayer &player,const Point &copyball,double frame);
__device__ bool cantouchOtherPlayer(DCtx &ctx ,DPlayer &otherPlayer,const Point &copyball,double frame);
__device__ bool cancatch(DCtx &ctx ,DPlayer &player,DBall &ball);
__device__ void letAIDecideUserInput(DCtx &ctx ,DPlayer &player,DBall &ball,DPlayer &theOtherPlayer,DInput &userInput);
// Upstream physics.js:417
__device__ bool isCollisionBetweenBallAndPlayerHappened(DCtx &ctx ,DBall &ball,double playerX,double playerY){
double diff=((ball.x)-(playerX));
if(((dabs(diff))<=(PLAYER_HALF_LENGTH))){
diff=((ball.y)-(playerY));
if(((dabs(diff))<=(PLAYER_HALF_LENGTH))){
return true;
}
}
return false;
}
// Upstream physics.js:434
__device__ bool processCollisionBetweenBallAndWorldAndSetBallPosition(DCtx &ctx ,DBall &ball){
ball.previousPreviousX=ball.previousX;
ball.previousPreviousY=ball.previousY;
ball.previousX=ball.x;
ball.previousY=ball.y;
ball.frame+=1.0;
double futureFineRotation=((ball.fineRotation)+(((int)(((ball.xVelocity)/(2.0)))|(int)(0.0))));
if(((futureFineRotation)<(0.0))){
futureFineRotation+=50.0;
}else if(((futureFineRotation)>(50.0))){
futureFineRotation+=(-(50.0));
}
ball.fineRotation=futureFineRotation;
ball.rotation=((int)(((ball.fineRotation)/(10.0)))|(int)(0.0));
double futureBallX=((ball.x)+(ball.xVelocity));
if(((((futureBallX)<(BALL_RADIUS)))||(((futureBallX)>(GROUND_WIDTH))))){
ball.xVelocity=(-(ball.xVelocity));
}
double futureBallY=((ball.y)+(ball.yVelocity));
if(((futureBallY)<(0.0))){
ball.yVelocity=1.0;
}
if(((((dabs(((ball.x)-(GROUND_HALF_WIDTH))))<(NET_PILLAR_HALF_WIDTH)))&&(((ball.y)>(NET_PILLAR_TOP_TOP_Y_COORD))))){
if(((ball.y)<=(NET_PILLAR_TOP_BOTTOM_Y_COORD))){
if(((ball.yVelocity)>(0.0))){
ball.yVelocity=(-(ball.yVelocity));
}
}else {
if(((ball.x)<(GROUND_HALF_WIDTH))){
ball.xVelocity=(-(dabs(ball.xVelocity)));
}else {
ball.xVelocity=dabs(ball.xVelocity);
}
}
}
futureBallY=((ball.y)+(ball.yVelocity));
if(((futureBallY)>(BALL_TOUCHING_GROUND_Y_COORD))){

ball.yVelocity=(-(ball.yVelocity));
ball.punchEffectX=ball.x;
ball.y=BALL_TOUCHING_GROUND_Y_COORD;
ball.punchEffectRadius=BALL_RADIUS;
ball.punchEffectY=((BALL_TOUCHING_GROUND_Y_COORD)+(BALL_RADIUS));
return true;
}
ball.y=futureBallY;
ball.x=((ball.x)+(ball.xVelocity));
ball.yVelocity+=1.0;
return false;
}
// Upstream physics.js:533
__device__ void processPlayerMovementAndSetPlayerPosition(DCtx &ctx ,DPlayer &player,DInput &userInput,DPlayer &theOtherPlayer,DBall &ball){
if(((player.isComputer)==(true))){
letAIDecideUserInput(ctx,player,ball,theOtherPlayer,userInput);
}
if(((player.state)==(4.0))){
player.lyingDownDurationLeft+=(-(1.0));
if(((player.lyingDownDurationLeft)<((-(1.0))))){
player.state=0.0;
}
return;
}
double playerVelocityX=0.0;
if(((player.state)<(5.0))){
if(((player.state)<(3.0))){
playerVelocityX=((userInput.xDirection)*(6.0));
}else {
playerVelocityX=((player.divingDirection)*(8.0));
}
}
double futurePlayerX=((player.x)+(playerVelocityX));
player.x=futurePlayerX;
if(((player.isPlayer2)==(false))){
if(((futurePlayerX)<(PLAYER_HALF_LENGTH))){
player.x=PLAYER_HALF_LENGTH;
}else if(((futurePlayerX)>(((GROUND_HALF_WIDTH)-(PLAYER_HALF_LENGTH))))){
player.x=((GROUND_HALF_WIDTH)-(PLAYER_HALF_LENGTH));
}
}else {
if(((futurePlayerX)<(((GROUND_HALF_WIDTH)+(PLAYER_HALF_LENGTH))))){
player.x=((GROUND_HALF_WIDTH)+(PLAYER_HALF_LENGTH));
}else if(((futurePlayerX)>(((GROUND_WIDTH)-(PLAYER_HALF_LENGTH))))){
player.x=((GROUND_WIDTH)-(PLAYER_HALF_LENGTH));
}
}
if(((((((player.state)<(3.0)))&&(((userInput.yDirection)==((-(1.0)))))))&&(((player.y)==(PLAYER_TOUCHING_GROUND_Y_COORD))))){
player.yVelocity=(-(16.0));
player.state=1.0;
player.frameNumber=0.0;

}
double futurePlayerY=((player.y)+(player.yVelocity));
player.y=futurePlayerY;
if(((futurePlayerY)<(PLAYER_TOUCHING_GROUND_Y_COORD))){
player.yVelocity+=1.0;
}else if(((futurePlayerY)>(PLAYER_TOUCHING_GROUND_Y_COORD))){
player.yVelocity=0.0;
player.y=PLAYER_TOUCHING_GROUND_Y_COORD;
player.frameNumber=0.0;
if(((player.state)==(3.0))){
player.state=4.0;
player.frameNumber=0.0;
player.lyingDownDurationLeft=3.0;
}else {
player.state=0.0;
}
}
if(((userInput.powerHit)==(1.0))){
if(((player.state)==(1.0))){
player.delayBeforeNextFrame=5.0;
player.frameNumber=0.0;
player.state=2.0;

}else if(((((player.state)==(0.0)))&&(((userInput.xDirection)!=(0.0))))){
player.state=3.0;
player.frameNumber=0.0;
player.divingDirection=userInput.xDirection;
player.yVelocity=(-(5.0));

}
}
if(((player.state)==(1.0))){
player.frameNumber=dmod((((player.frameNumber)+(1.0))),(3.0));
}else if(((player.state)==(2.0))){
if(((player.delayBeforeNextFrame)<(1.0))){
player.frameNumber+=1.0;
if(((player.frameNumber)>(4.0))){
player.frameNumber=0.0;
player.state=1.0;
}
}else {
player.delayBeforeNextFrame-=1.0;
}
}else if(((player.state)==(0.0))){
player.delayBeforeNextFrame+=1.0;
if(((player.delayBeforeNextFrame)>(3.0))){
player.delayBeforeNextFrame=0.0;
double futureFrameNumber=((player.frameNumber)+(player.normalStatusArmSwingDirection));
if(((((futureFrameNumber)<(0.0)))||(((futureFrameNumber)>(4.0))))){
player.normalStatusArmSwingDirection=(-(player.normalStatusArmSwingDirection));
}
player.frameNumber=((player.frameNumber)+(player.normalStatusArmSwingDirection));
}
}
if(((player.gameEnded)==(true))){
if(((player.state)==(0.0))){
if(((player.isWinner)==(true))){
player.state=5.0;

}else {
player.state=6.0;
}
player.delayBeforeNextFrame=0.0;
player.frameNumber=0.0;
}
processGameEndFrameFor(ctx,player);
}
}
// Upstream physics.js:697
__device__ void processGameEndFrameFor(DCtx &ctx ,DPlayer &player){
if(((((player.gameEnded)==(true)))&&(((player.frameNumber)<(4.0))))){
player.delayBeforeNextFrame+=1.0;
if(((player.delayBeforeNextFrame)>(4.0))){
player.delayBeforeNextFrame=0.0;
player.frameNumber+=1.0;
}
}
}
// Upstream physics.js:719
__device__ void processCollisionBetweenBallAndPlayer(DCtx &ctx ,DBall &ball,double playerX,DInput &userInput,double playerState){
if(((ball.x)<(playerX))){
ball.xVelocity=(-(((int)(((dabs(((ball.x)-(playerX))))/(3.0)))|(int)(0.0))));
}else if(((ball.x)>(playerX))){
ball.xVelocity=((int)(((dabs(((ball.x)-(playerX))))/(3.0)))|(int)(0.0));
}
if(((ball.xVelocity)==(0.0))){
ball.xVelocity=((dmod((rand(ctx)),(3.0)))-(1.0));
}
double ballAbsYVelocity=dabs(ball.yVelocity);
ball.yVelocity=(-(ballAbsYVelocity));
if(((ballAbsYVelocity)<(15.0))){
ball.yVelocity=(-(15.0));
}
if(((playerState)==(2.0))){
if(((ball.x)<(GROUND_HALF_WIDTH))){
ball.xVelocity=((((dabs(userInput.xDirection))+(1.0)))*(10.0));
}else {
ball.xVelocity=(((-(((dabs(userInput.xDirection))+(1.0)))))*(10.0));
}
ball.punchEffectX=ball.x;
ball.punchEffectY=ball.y;
ball.yVelocity=((((dabs(ball.yVelocity))*(userInput.yDirection)))*(2.0));
ball.punchEffectRadius=BALL_RADIUS;

ball.isPowerHit=true;
}else {
ball.isPowerHit=false;
}
}
// Upstream physics.js:932
__device__ double playerYpredictNow(DCtx &ctx ,DPlayer &player,double frame){
if(((player.state)==(0.0))){
double total=(-(16.0));
double speed=(-(15.0));
for(double i=0.0;((i)<(frame));i++){
total+=speed;
speed+=1.0;
}
if(((total)>(0.0))){
return PLAYER_TOUCHING_GROUND_Y_COORD;
}
return ((PLAYER_TOUCHING_GROUND_Y_COORD)+(total));
}else {
double speed=player.yVelocity;
double realY=((player.y)+(speed));
for(double i=0.0;((i)<(frame));i++){
speed+=1.0;
realY+=speed;
}
if(((realY)>(PLAYER_TOUCHING_GROUND_Y_COORD))){
return PLAYER_TOUCHING_GROUND_Y_COORD;
}
return realY;
}
}
// Upstream physics.js:958
__device__ double playerYpredictLoopJump(DCtx &ctx ,DPlayer &player,double frame){
if(((player.state)==(0.0))){
double total=(-(16.0));
double speed=(-(15.0));
for(double i=0.0;((i)<(frame));i++){
total+=speed;
speed+=1.0;
if(((speed)==(17.0))){
speed=(-(16.0));
}
}
return ((PLAYER_TOUCHING_GROUND_Y_COORD)+(total));
}else {
double speed=player.yVelocity;
double realY=((player.y)+(speed));
for(double i=0.0;((i)<(frame));i++){
speed+=1.0;
if(((speed)==(17.0))){
speed=(-(16.0));
}
realY+=speed;
}
if(((realY)>(244.0))){
realY=244.0;
}
return realY;
}
}
// Upstream physics.js:987
__device__ double otherPlayerYpredictBeforeMove(DCtx &ctx ,DPlayer &otherPlayer,double frame){
return playerYpredictLoopJump(ctx,otherPlayer,frame);
}
// Upstream physics.js:991
__device__ double otherPlayerYpredictAfterMove(DCtx &ctx ,DPlayer &otherPlayer,double frame){
if(((otherPlayer.state)==(0.0))){
double total=0.0;
double speed=(-(16.0));
for(double i=0.0;((i)<(frame));i++){
total+=speed;
speed+=1.0;
if(((speed)==(17.0))){
speed=(-(16.0));
}
}
return ((PLAYER_TOUCHING_GROUND_Y_COORD)+(total));
}else {
double speed=otherPlayer.yVelocity;
double realY=otherPlayer.y;
for(double i=0.0;((i)<(frame));i++){
realY+=speed;
speed+=1.0;
if(((speed)==(17.0))){
speed=(-(16.0));
}
}
if(((realY)>(PLAYER_TOUCHING_GROUND_Y_COORD))){
realY=PLAYER_TOUCHING_GROUND_Y_COORD;
}
return realY;
}
}
// Upstream physics.js:1020
__device__ double otherPlayerYpredictByEngineOrder(DCtx &ctx ,DPlayer &otherPlayer,double frame){
return (otherPlayer.isPlayer2?otherPlayerYpredictBeforeMove(ctx,otherPlayer,frame):otherPlayerYpredictAfterMove(ctx,otherPlayer,frame));
}
// Upstream physics.js:1033
__device__ bool sameside(DCtx &ctx ,DPlayer &player,double ballX){
if(((ballX)==(GROUND_HALF_WIDTH))){
return true;
}
return (player.isPlayer2?((ballX)>(GROUND_HALF_WIDTH)):((ballX)<(GROUND_HALF_WIDTH)));
}
// Upstream physics.js:1049
__device__ bool samesideloss(DCtx &ctx ,DPlayer &player,double ballX){
return (player.isPlayer2?((ballX)>=(GROUND_HALF_WIDTH)):((ballX)<(GROUND_HALF_WIDTH)));
}
// Upstream physics.js:1055
__device__ bool isBallComingFromBackForPlayer(DCtx &ctx ,DPlayer &player,double xVelocity){
double isNegativeVelocity=((xVelocity)<(0.0));
return ((isNegativeVelocity)==(player.isPlayer2));
}
// Upstream physics.js:1060
__device__ bool isBallComingFromFrontForPlayer(DCtx &ctx ,DPlayer &player,double xVelocity){
double isPositiveVelocity=((xVelocity)>(0.0));
return ((isPositiveVelocity)==(player.isPlayer2));
}
// Upstream physics.js:1065
__device__ bool isTargetInFrontOfOriginForPlayer(DCtx &ctx ,DPlayer &player,double originX,double targetX){
double isTargetInFront=((targetX)<(originX));
return ((isTargetInFront)==(player.isPlayer2));
}
// Upstream physics.js:1070
__device__ bool areBallAndExpectedLandingOnSameSideOfPlayer(DCtx &ctx ,DPlayer &player,double ballX,double expectedX){
return ((((expectedX)>(player.x)))==(((ballX)>(player.x))));
}
// Upstream physics.js:1074
__device__ bool canblockOtherPlayer(DCtx &ctx ,DPlayer &otherPlayer,const Trajectory &predict){
double first=true;
for(double frame=0.0;((frame)<(predict.length));frame++){
if(sameside(ctx,otherPlayer,predict[(int)(frame)].x)){
if(first){
if(((predict[(int)(frame)].y)>(NET_PILLAR_TOP_BOTTOM_Y_COORD))){
return false;
}
first=false;
}
if(((dabs(((predict[(int)(frame)].x)-(GROUND_HALF_WIDTH))))>(60.0))){
return false;
}
if(((dabs(((predict[(int)(frame)].y)-(otherPlayerYpredictByEngineOrder(ctx,otherPlayer,((frame)+(1.0)))))))<=(PLAYER_HALF_LENGTH))){
return true;
}
}
}
return false;
}
// Upstream physics.js:1108
__device__ bool cantouchSelf(DCtx &ctx ,DPlayer &player,const Point &copyball,double frame){
if(((copyball.y)<(76.0))){
return false;
}
if(((sameside(ctx,player,copyball.x))&&(((dabs(((copyball.x)-(player.x))))<=(((((((6.0)*(frame)))+(PLAYER_HALF_LENGTH)))+(6.0))))))){
double needframe=(-(1.0));
if(((player.state)>(0.0))){
needframe=((((16.0)-(player.yVelocity)))-((player.isPlayer2?1.0:0.0)));
if(((frame)<(needframe))){
return ((dabs(((copyball.y)-(playerYpredictNow(ctx,player,frame)))))<=(PLAYER_HALF_LENGTH));
}
}
double top=((PLAYER_TOUCHING_GROUND_Y_COORD)-(PLAYER_HALF_LENGTH));
double speed=(-(16.0));
for(double count=0.0;((count)<(((frame)-(needframe))));count++){
top+=speed;
speed+=1.0;
if(((speed)>(0.0))){
break;
}
}
return ((copyball.y)>=(top));
}
return false;
}
// Upstream physics.js:1148
__device__ bool cantouchOtherPlayer(DCtx &ctx ,DPlayer &otherPlayer,const Point &copyball,double frame){
if(((copyball.y)<(76.0))){
return false;
}
if(((sameside(ctx,otherPlayer,copyball.x))&&(((dabs(((copyball.x)-(otherPlayer.x))))<=(((((((6.0)*(frame)))+(PLAYER_HALF_LENGTH)))+(6.0))))))){
double needframe=(-(1.0));
if(((otherPlayer.state)>(0.0))){
needframe=((((16.0)-(otherPlayer.yVelocity)))-((otherPlayer.isPlayer2?1.0:0.0)));
if(((frame)<(needframe))){
return ((dabs(((copyball.y)-(otherPlayerYpredictByEngineOrder(ctx,otherPlayer,frame)))))<=(PLAYER_HALF_LENGTH));
}
}
double top=((PLAYER_TOUCHING_GROUND_Y_COORD)-(PLAYER_HALF_LENGTH));
double speed=(-(16.0));
for(double count=0.0;((count)<(((frame)-(needframe))));count++){
top+=speed;
speed+=1.0;
if(((speed)>(0.0))){
break;
}
}
return ((copyball.y)>=(top));
}
return false;
}
// Upstream physics.js:1186
__device__ bool cancatch(DCtx &ctx ,DPlayer &player,DBall &ball){
for(double frame=0.0;((frame)<(ball.path.length));frame++){
auto copyball=ball.path[(int)(frame)];
if(((((copyball.y)>=(((PLAYER_TOUCHING_GROUND_Y_COORD)-(PLAYER_HALF_LENGTH)))))&&(((dabs(((player.x)-(copyball.x))))<=(((((PLAYER_HALF_LENGTH)+(((6.0)*(frame)))))+(6.0))))))){
return true;
}
}
return false;
}
// Upstream physics.js:1214
__device__ void letAIDecideUserInput(DCtx &ctx ,DPlayer &player,DBall &ball,DPlayer &theOtherPlayer,DInput &userInput){
userInput.xDirection=0.0;
userInput.yDirection=0.0;
userInput.powerHit=0.0;
if(((((ball.frame)<(5.0)))&&((player.isPlayer2?ball.isPlayer2Serve:(!(ball.isPlayer2Serve)))))){
player.tactics=3.0;
}
if(((player.tactics)==(0.0))){
double virtualExpectedLandingPointX=player.x;
double maychange=false;
double diving=false;
if(((((player.isCollisionWithBallHappened)&&(((player.goodtime)>((-(1.0)))))))&&(((player.secondattack)>((-(1.0))))))){
player.goodtime=(-(1.0));
player.secondattack=(-(1.0));
player.fancy=false;
player.juke=false;
player.secondjump=false;
player.frontfram=(-(1.0));

}
double keep_touch=true;
for(double frame=0.0;((frame)<(ball.path.length));frame++){
auto copyball=ball.path[(int)(frame)];
if((((!(sameside(ctx,theOtherPlayer,copyball.x))))&&(cantouchSelf(ctx,player,copyball,frame)))){
break;
}
if(cantouchOtherPlayer(ctx,theOtherPlayer,copyball,frame)){
maychange=true;
if(((((theOtherPlayer.isCollisionWithBallHappened)&&(((theOtherPlayer.state)==(2.0)))))&&(keep_touch))){
maychange=false;
}
}else {
keep_touch=false;
}
}
if(((((((player.yVelocity)==(16.0)))&&(((player.y)==(244.0)))))&&(player.secondjump))){
userInput.yDirection=(-(1.0));

player.secondjump=false;
}
if(((((maychange)&&(((player.goodtime)<(0.0)))))&&(((player.secondattack)<(0.0))))){
double short_len=1000.0;
double short_x=ball.expectedLandingPointX;
double short_direct=4.0;
player.cooldown=0.0;
double keep_touch=true;
for(double frame=0.0;((((frame)<(ball.path.length)))&&(((frame)<(32.0))));frame++){
auto copyball=ball.path[(int)(frame)];
if(cantouchOtherPlayer(ctx,theOtherPlayer,copyball,frame)){
if(((((theOtherPlayer.isCollisionWithBallHappened)&&(((theOtherPlayer.state)==(2.0)))))&&(keep_touch))){
continue;
}
for(double direct=0.0;((direct)<(6.0));direct++){
auto predict=copyball.predict[(int)(direct)];
if(((((((((direct)>(3.0)))&&(((predict.length)>(3.0)))))&&(((predict[(int)(3.0)].yVelocity)<(3.0)))))&&(sameside(ctx,theOtherPlayer,predict[(int)(1.0)].x)))){
short_len=0.0;
short_x=GROUND_HALF_WIDTH;
break;
}else {
if(sameside(ctx,player,predict[(int)(((predict.length)-(1.0)))].x)){
if(((predict.length)<(short_len))){
short_len=predict.length;
short_x=predict[(int)(((predict.length)-(1.0)))].x;
short_direct=direct;
}
if(((predict.length)==(short_len))){
short_x=((int)(((((short_x)+(predict[(int)(((predict.length)-(1.0)))].x)))/(2.0)))|(int)(0.0));
if(((((direct)==(0.0)))||(((direct)==(3.0))))){
short_direct=direct;
}
}
}
}
}
if(((((theOtherPlayer.state)>(0.0)))&&((!(theOtherPlayer.isCollisionWithBallHappened))))){
break;
}
}else {
keep_touch=false;
}
if(((short_len)==(0.0))){
break;
}
}
if(((ctx.defense)==(0.0))){
short_x=((GROUND_HALF_WIDTH)+((player.isPlayer2?108.0:(-(108.0)))));
}
if(((ctx.defense)==(1.0))){
short_x=((int)(((((GROUND_HALF_WIDTH)+((player.isPlayer2?54.0:(-(54.0))))))+((((((player.isPlayer2?1.0:(-(1.0))))*(dabs(((theOtherPlayer.x)-(GROUND_HALF_WIDTH))))))/(2.0)))))|(int)(0.0));
}
if(((ctx.defense)==(2.0))){
short_x=((GROUND_HALF_WIDTH)+((((player.isPlayer2?1.0:(-(1.0))))*(dabs(((theOtherPlayer.x)-(GROUND_HALF_WIDTH)))))));
}
if(((((((ctx.defense)==(4.0)))&&(((dabs(((short_x)-(GROUND_HALF_WIDTH))))>(44.0)))))&&(((((player.state)==(0.0)))||((!(((((((((short_direct)==(0.0)))||(((short_direct)==(3.0)))))&&(((player.yVelocity)<(0.0)))))&&(((dabs(((short_x)-(GROUND_HALF_WIDTH))))>(((GROUND_HALF_WIDTH)-(PLAYER_HALF_LENGTH))))))))))))){
short_x=((GROUND_HALF_WIDTH)+((player.isPlayer2?44.0:(-(44.0)))));
}
virtualExpectedLandingPointX=short_x;
if(((((ctx.capability.jump)&&(((theOtherPlayer.yVelocity)==((-(10.0)))))))&&(((theOtherPlayer.state)==(1.0))))){
userInput.yDirection=(-(1.0));
virtualExpectedLandingPointX=GROUND_HALF_WIDTH;
}
}else {
player.cooldown+=1.0;
if(((player.cooldown)>(ctx.delay))){
virtualExpectedLandingPointX=ball.expectedLandingPointX;
}
if(((ball.path.length)>(24.0))){
virtualExpectedLandingPointX=((ball.expectedLandingPointX)+((((player.isPlayer2?(-(6.0)):6.0))*(((ball.path.length)-(24.0))))));
}
if(((((((((player.state)>(0.0)))&&(((player.yVelocity)<(17.0)))))&&((!(((((player.yVelocity)==(16.0)))&&(((player.y)==(244.0)))))))))&&((!(player.isCollisionWithBallHappened))))){
for(double frame=0.0;((frame)<(ball.path.length));frame++){
auto copyball=ball.path[(int)(frame)];
if(((((sameside(ctx,player,copyball.x))&&(((dabs(((playerYpredictNow(ctx,player,frame))-(copyball.y))))<=(PLAYER_HALF_LENGTH)))))&&(((dabs(((player.x)-(copyball.x))))<=(((((((6.0)*(frame)))+(PLAYER_HALF_LENGTH)))+(6.0))))))){
virtualExpectedLandingPointX=copyball.x;
break;
}
}
}
if(((((((((((player.state)>(0.0)))&&(((player.yVelocity)==(((ball.yVelocity)-(1.0)))))))&&(player.isCollisionWithBallHappened)))&&(((dabs(((playerYpredictNow(ctx,player,0.0))-(ball.y))))<=(PLAYER_HALF_LENGTH)))))&&(((dabs(((player.x)-(ball.x))))<=(((PLAYER_HALF_LENGTH)+(6.0))))))){
double cansmash=true;
if(((ball.path.length)>(1.0))){
auto predictball=ball.path[(int)(1.0)].predict[(int)(5.0)];
if(((samesideloss(ctx,theOtherPlayer,predictball[(int)(((predictball.length)-(1.0)))].x))&&(((predictball.length)<(10.0))))){
cansmash=true;
}else {
cansmash=false;
}
}
if(((((((((ball.xVelocity)!=(0.0)))&&(isBallComingFromBackForPlayer(ctx,player,ball.xVelocity))))&&(((ball.yVelocity)<(13.0)))))&&((!(cansmash))))){
virtualExpectedLandingPointX=((ball.x)+((((player.isPlayer2?1.0:(-(1.0))))*(((PLAYER_HALF_LENGTH)-(3.0))))));
}else {
if(((dabs(((player.x)-(ball.x))))>(PLAYER_HALF_LENGTH))){
virtualExpectedLandingPointX=player.x;
}else {
if(((dabs(ball.xVelocity))<(2.0))){
if(player.isPlayer2){
virtualExpectedLandingPointX=GROUND_WIDTH;
}else {
virtualExpectedLandingPointX=0.0;
}
}else {
if(((ball.xVelocity)<(0.0))){
virtualExpectedLandingPointX=GROUND_WIDTH;
}else {
virtualExpectedLandingPointX=0.0;
}
}
}
}
}
if(((((ball.yVelocity)>(60.0)))&&(((ball.y)<(((244.0)-(32.0))))))){
virtualExpectedLandingPointX=GROUND_HALF_WIDTH;
userInput.yDirection=(-(1.0));
}
if(((((((player.cooldown)>(ctx.delay)))&&(((((player.secondattack)<(0.0)))||(((((player.secondattack)>((-(1.0)))))&&(((((player.state)==(0.0)))||(((player.yVelocity)==(16.0)))))))))))&&(((player.state)<(3.0))))){
double shortPath=100.0;
double testflag=true;
if(((((((((((((((((((player.goodtime)!=(0.0)))&&((!(player.fancy)))))&&(((player.state)>(0.0)))))&&(((player.yVelocity)<(17.0)))))&&((!(((((player.yVelocity)==(16.0)))&&(((player.y)==(244.0)))))))))&&(((dabs(((playerYpredictNow(ctx,player,0.0))-(ball.y))))<=(PLAYER_HALF_LENGTH)))))&&(((dabs(((player.x)-(ball.x))))<=(((PLAYER_HALF_LENGTH)+(6.0)))))))&&(sameside(ctx,player,ball.x))))&&((!(player.isCollisionWithBallHappened))))){
auto copyball=ball.path[(int)(0.0)];
double flatX=0.0;
double dropX=0.0;
for(double direct=0.0;((ctx.capability.fancy)&&(((direct)<(6.0))));direct++){
if(((((dabs(((player.x)-(ball.x))))>(PLAYER_HALF_LENGTH)))&&(((dmod((direct),(2.0)))==(0.0))))){
continue;
}
auto predict=copyball.predict[(int)(direct)];
for(double predictframe=1.0;((predictframe)<(((predict.length)-(1.0))));predictframe++){
auto predictball=predict[(int)(predictframe)];
if((!(sameside(ctx,player,predictball.x)))){
break;
}
if(((((((direct)==(2.0)))&&(((dabs(((predictball.x)-(GROUND_HALF_WIDTH))))<(NET_PILLAR_HALF_WIDTH)))))&&(((predictball.y)>(NET_PILLAR_TOP_BOTTOM_Y_COORD))))){
dropX=predictball.x;
}
if(((((direct)==(3.0)))&&(((dabs(((predictball.x)-(GROUND_HALF_WIDTH))))<(NET_PILLAR_HALF_WIDTH))))){
flatX=predictball.x;
}
if(((((((((((((((((dmod((true_rand(ctx)),(10.0)))<(7.0)))&&(((direct)==(3.0)))))&&(((playerYpredictLoopJump(ctx,player,((predictframe)+(1.0))))==(228.0)))))&&(((dabs(((predictball.y)-(playerYpredictLoopJump(ctx,player,((predictframe)+(1.0)))))))<=(PLAYER_HALF_LENGTH)))))&&(((dabs(((predict[(int)(((predictframe)-(1.0)))].y)-(playerYpredictLoopJump(ctx,player,predictframe)))))>(PLAYER_HALF_LENGTH)))))&&(((dabs(((predictball.x)-(player.x))))<=(((((((6.0)*(predictframe)))+(PLAYER_HALF_LENGTH)))+(6.0)))))))&&(((dabs(((player.x)-(flatX))))>(((PLAYER_HALF_LENGTH)-(12.0)))))))&&(((((predictframe)-(10000.0)))<(shortPath))))){

shortPath=((predictframe)-(10000.0));
player.goodtime=0.0;
double shift=(((predictball.x)<(copyball.x))?(((-(PLAYER_HALF_LENGTH)))+(9.0)):((PLAYER_HALF_LENGTH)-(9.0)));
player.attackX=((copyball.x)+(shift));
player.direction=direct;
userInput.yDirection=(-(1.0));
player.fancy=true;
player.secondX=((predictball.x)+((((player.isPlayer2?1.0:(-(1.0))))*(((int)(((dabs(((predictball.x)-(GROUND_HALF_WIDTH))))/(10.0)))|(int)(0.0))))));
player.secondattack=((predictframe)+(1.0));
player.secondjump=true;

}
if(((((((((((((((((dmod((true_rand(ctx)),(10.0)))<(7.0)))&&(((direct)==(2.0)))))&&(((playerYpredictLoopJump(ctx,player,((predictframe)+(1.0))))!=(244.0)))))&&(((dabs(((predictball.y)-(playerYpredictLoopJump(ctx,player,((predictframe)+(1.0)))))))<=(PLAYER_HALF_LENGTH)))))&&(((dabs(((predict[(int)(((predictframe)-(1.0)))].y)-(playerYpredictLoopJump(ctx,player,predictframe)))))>(PLAYER_HALF_LENGTH)))))&&(((dabs(((predictball.x)-(player.x))))<=(((((((6.0)*(predictframe)))+(PLAYER_HALF_LENGTH)))+(6.0)))))))&&(((((predictframe)-(100.0)))<(shortPath)))))&&((!(((((dabs(((predictball.x)-(GROUND_HALF_WIDTH))))>(20.0)))||(((predictball.y)>(176.0))))))))){
shortPath=((predictframe)-(100.0));
player.goodtime=0.0;
double shift=(((predictball.x)<(copyball.x))?(((-(PLAYER_HALF_LENGTH)))+(3.0)):((PLAYER_HALF_LENGTH)-(3.0)));
player.attackX=((copyball.x)+(shift));
player.direction=direct;
userInput.yDirection=(-(1.0));
player.fancy=true;
player.secondX=((predictball.x)+((player.isPlayer2?(((-(PLAYER_HALF_LENGTH)))+(9.0)):((PLAYER_HALF_LENGTH)-(9.0)))));
player.secondattack=((predictframe)+(1.0));
player.secondjump=true;

}
if(((((((((((((((dmod((true_rand(ctx)),(10.0)))<(7.0)))&&(((direct)==(2.0)))))&&(((dropX)!=(0.0)))))&&(((dabs(((player.x)-(dropX))))>(PLAYER_HALF_LENGTH)))))&&(((dabs(((predictball.y)-(playerYpredictNow(ctx,player,((predictframe)+(1.0)))))))<=(PLAYER_HALF_LENGTH)))))&&(((dabs(((predictball.x)-(player.x))))<=(((((((6.0)*(predictframe)))+(PLAYER_HALF_LENGTH)))+(6.0)))))))&&(((((predictframe)-(100.0)))<=(shortPath))))){
shortPath=((predictframe)-(100.0));
player.goodtime=0.0;
double shift=(((predictball.x)<(copyball.x))?(((-(PLAYER_HALF_LENGTH)))+(3.0)):((PLAYER_HALF_LENGTH)-(3.0)));
player.attackX=((copyball.x)+(shift));
player.direction=(isTargetInFrontOfOriginForPlayer(ctx,player,copyball.x,predictball.x)?direct:(-(direct)));
userInput.yDirection=(-(1.0));
player.fancy=true;
player.secondX=((predictball.x)+((player.isPlayer2?(((-(PLAYER_HALF_LENGTH)))+(3.0)):((PLAYER_HALF_LENGTH)-(3.0)))));
if(((dabs(((player.secondX)-(dropX))))<=(PLAYER_HALF_LENGTH))){
player.secondX=((dropX)+((player.isPlayer2?((PLAYER_HALF_LENGTH)+(4.0)):(((-(PLAYER_HALF_LENGTH)))-(4.0)))));
}
player.secondattack=((predictframe)+(1.0));
player.secondjump=false;

break;
}
if(((((((((((((((dmod((true_rand(ctx)),(10.0)))<(7.0)))&&(((direct)==(3.0)))))&&(((predictframe)>(3.0)))))&&(((dabs(((predictball.y)-(playerYpredictNow(ctx,player,((predictframe)+(1.0)))))))<=(PLAYER_HALF_LENGTH)))))&&(((dabs(((predictball.x)-(player.x))))<=(((((((6.0)*(predictframe)))+(PLAYER_HALF_LENGTH)))+(6.0)))))))&&(((dabs(((player.x)-(flatX))))>(((PLAYER_HALF_LENGTH)-(12.0)))))))&&(((((predictframe)-(1000.0)))<=(shortPath))))){
shortPath=((predictframe)-(1000.0));
player.goodtime=0.0;
double shift=(((predictball.x)<(copyball.x))?(((-(PLAYER_HALF_LENGTH)))+(9.0)):((PLAYER_HALF_LENGTH)-(9.0)));
player.attackX=((copyball.x)+(shift));
player.direction=(isTargetInFrontOfOriginForPlayer(ctx,player,copyball.x,predictball.x)?direct:(-(direct)));
userInput.yDirection=(-(1.0));
player.fancy=true;
player.secondX=((predictball.x)+((player.isPlayer2?(((-(PLAYER_HALF_LENGTH)))+(3.0)):((PLAYER_HALF_LENGTH)-(3.0)))));
if(((dabs(((player.secondX)-(flatX))))<=(PLAYER_HALF_LENGTH))){
player.secondX=((flatX)+((player.isPlayer2?((PLAYER_HALF_LENGTH)+(4.0)):(((-(PLAYER_HALF_LENGTH)))-(4.0)))));
}
player.secondattack=((predictframe)+(1.0));
player.secondjump=false;

break;
}
if(((((((((((dmod((true_rand(ctx)),(10.0)))<(7.0)))&&(((dabs(((predictball.y)-(playerYpredictNow(ctx,player,((predictframe)+(1.0)))))))<=(PLAYER_HALF_LENGTH)))))&&(((dabs(((predict[(int)(((predictframe)-(1.0)))].y)-(playerYpredictNow(ctx,player,predictframe)))))>(PLAYER_HALF_LENGTH)))))&&(((dabs(((predictball.x)-(player.x))))<=(((((((6.0)*(predictframe)))+(PLAYER_HALF_LENGTH)))+(6.0)))))))&&(((((predictframe)-(100.0)))<=(shortPath))))){
shortPath=((predictframe)-(100.0));
player.goodtime=0.0;
double shift=(((predictball.x)<(copyball.x))?(((-(PLAYER_HALF_LENGTH)))+((((dmod((direct),(2.0)))==(1.0))?9.0:3.0))):((PLAYER_HALF_LENGTH)-((((dmod((direct),(2.0)))==(1.0))?9.0:3.0))));
player.attackX=((copyball.x)+(shift));
player.direction=(isTargetInFrontOfOriginForPlayer(ctx,player,copyball.x,predictball.x)?direct:(-(direct)));
player.fancy=true;
player.secondX=((predictball.x)+((player.isPlayer2?(((-(PLAYER_HALF_LENGTH)))+(9.0)):((PLAYER_HALF_LENGTH)-(9.0)))));
player.secondattack=((predictframe)+(1.0));
player.secondjump=false;

break;
}
}
}
if(((((shortPath)>((-(1.0)))))&&((!(((((player.state)==(1.0)))&&(((player.yVelocity)==(16.0))))))))){
for(double direct=0.0;((direct)<(6.0));direct++){
if(((((dabs(((player.x)-(ball.x))))>(PLAYER_HALF_LENGTH)))&&(((dmod((direct),(2.0)))==(0.0))))){
continue;
}
auto predict=copyball.predict[(int)(direct)];
if(((((samesideloss(ctx,theOtherPlayer,predict[(int)(((predict.length)-(1.0)))].x))||(((((player.state)==(2.0)))&&(((predict.length)>(20.0)))))))&&(((predict.length)<(shortPath))))){
shortPath=predict.length;
player.goodtime=0.0;
player.attackX=copyball.x;
player.direction=direct;

}
}
}
if(((((shortPath)>((-(1.0)))))&&(((player.state)==(2.0))))){
double count=0.0;
for(double direct=0.0;((direct)<(6.0));direct++){
auto predict=copyball.predict[(int)(direct)];
auto predictball=predict[(int)(((predict.length)-(1.0)))];
if(sameside(ctx,player,predictball.x)){
count++;
}
}
if(((count)==(6.0))){
auto safeball=copyball.predict[(int)(1.0)];
shortPath=safeball.length;
player.goodtime=0.0;
player.attackX=copyball.x;
player.direction=1.0;

}
}
}
if(((player.goodtime)<(0.0))){
if(((((((((((player.state)==(0.0)))&&(((dabs(((((player.y)-(16.0)))-(ball.y))))<=(PLAYER_HALF_LENGTH)))))&&(((dabs(((player.x)-(ball.x))))<=(((PLAYER_HALF_LENGTH)+(6.0)))))))&&(sameside(ctx,player,ball.x))))&&((!(player.isCollisionWithBallHappened))))){
auto copyball=ball.path[(int)(0.0)];
for(double direct=0.0;((ctx.capability.fancy)&&(((direct)<(2.0))));direct++){
if(((((dabs(((player.x)-(ball.x))))>(PLAYER_HALF_LENGTH)))&&(((dmod((direct),(2.0)))==(0.0))))){
continue;
}
if(((((direct)==(0.0)))&&(((ball.yVelocity)>(60.0))))){
continue;
}
auto predict=copyball.predict[(int)(direct)];
for(double predictframe=1.0;((predictframe)<(((predict.length)-(1.0))));predictframe++){
auto predictball=predict[(int)(predictframe)];
if((!(sameside(ctx,player,predictball.x)))){
break;
}
if(((((((((((dmod((true_rand(ctx)),(10.0)))<(7.0)))&&(((dabs(((predictball.y)-(playerYpredictNow(ctx,player,((predictframe)+(1.0)))))))<=(PLAYER_HALF_LENGTH)))))&&(((dabs(((predict[(int)(((predictframe)-(1.0)))].y)-(playerYpredictNow(ctx,player,predictframe)))))>(PLAYER_HALF_LENGTH)))))&&(((dabs(((predictball.x)-(player.x))))<=(((((((6.0)*(predictframe)))+(PLAYER_HALF_LENGTH)))+(6.0)))))))&&(((((predictframe)-(100.0)))<=(shortPath))))){
shortPath=((predictframe)-(100.0));
player.goodtime=0.0;
double shift=(((predictball.x)<(copyball.x))?(((-(PLAYER_HALF_LENGTH)))+((((dmod((direct),(2.0)))==(1.0))?9.0:3.0))):((PLAYER_HALF_LENGTH)-((((dmod((direct),(2.0)))==(1.0))?9.0:3.0))));
player.attackX=((copyball.x)+(shift));
player.direction=direct;
userInput.yDirection=(-(1.0));
player.fancy=true;
player.secondX=((predictball.x)+((player.isPlayer2?(((-(PLAYER_HALF_LENGTH)))+(9.0)):((PLAYER_HALF_LENGTH)-(9.0)))));
player.juke=false;
if(((((direct)==(1.0)))&&(((dabs(((predictball.x)-(GROUND_HALF_WIDTH))))<(40.0))))){
player.secondX=((predictball.x)+((player.isPlayer2?PLAYER_HALF_LENGTH:(-(PLAYER_HALF_LENGTH)))));
player.juke=true;
}
player.secondattack=((predictframe)+(1.0));

break;
}
}
}
if(((((((((((player.secondattack)<(0.0)))&&(((shortPath)>((-(1.0)))))))&&(sameside(ctx,player,ball.expectedLandingPointX))))&&(((dabs(((player.x)-(ball.expectedLandingPointX))))>(((((ball.path.length)*(6.0)))+(PLAYER_HALF_LENGTH)))))))&&((!(cancatch(ctx,player,ball)))))){
for(double direct=0.0;((direct)<(2.0));direct++){
if(((((dabs(((player.x)-(ball.x))))>(PLAYER_HALF_LENGTH)))&&(((dmod((direct),(2.0)))==(0.0))))){
continue;
}
auto predict=copyball.predict[(int)(direct)];
if(((((samesideloss(ctx,theOtherPlayer,predict[(int)(((predict.length)-(1.0)))].x))||(((predict.length)>(20.0)))))&&(((((predict.length)<(shortPath)))||(((((predict.length)==(shortPath)))&&(((dmod((true_rand(ctx)),(2.0)))<(1.0))))))))){
shortPath=predict.length;
player.goodtime=0.0;
player.attackX=copyball.x;
player.direction=direct;
userInput.yDirection=(-(1.0));

}
}
}
}else {
for(double frame=1.0;((((frame)<(ball.path.length)))&&(((frame)<(33.0))));frame++){
auto copyball=ball.path[(int)(frame)];
if(((((((((((((((dabs(((ball.x)-(GROUND_HALF_WIDTH))))>(dabs(((player.x)-(GROUND_HALF_WIDTH))))))&&(sameside(ctx,player,ball.x))))&&(((playerYpredictNow(ctx,player,frame))!=(244.0)))))&&(((((copyball.xVelocity)==(0.0)))||(isBallComingFromBackForPlayer(ctx,player,copyball.xVelocity))))))&&(((dabs(((playerYpredictNow(ctx,player,frame))-(copyball.y))))<=(PLAYER_HALF_LENGTH)))))&&(sameside(ctx,player,copyball.x))))&&(((dabs(((player.x)-(copyball.x))))<=(((((6.0)*(frame)))+(PLAYER_HALF_LENGTH))))))){
double flatX=0.0;
for(double direct=0.0;((ctx.capability.fancy)&&(((direct)<(6.0))));direct++){
if(((((shortPath)<(0.0)))&&(((player.direction)==(4.0))))){
break;
}
auto predict=copyball.predict[(int)(direct)];
for(double predictframe=1.0;((predictframe)<(((predict.length)-(1.0))));predictframe++){
auto predictball=predict[(int)(predictframe)];
if((!(sameside(ctx,player,predictball.x)))){
break;
}
if(((((direct)==(3.0)))&&(((dabs(((predictball.x)-(GROUND_HALF_WIDTH))))<(NET_PILLAR_HALF_WIDTH))))){
flatX=predictball.x;
}
if(((((((((((((((((((dmod((true_rand(ctx)),(10.0)))<(2.0)))&&(((direct)==(3.0)))))&&(((frame)>(1.0)))))&&(((predictframe)>(3.0)))))&&(isTargetInFrontOfOriginForPlayer(ctx,player,copyball.x,predictball.x))))&&(((dabs(((predictball.y)-(playerYpredictNow(ctx,player,((((frame)+(predictframe)))+(1.0)))))))<=(PLAYER_HALF_LENGTH)))))&&(((dabs(((copyball.x)-(GROUND_HALF_WIDTH))))>(PLAYER_LENGTH)))))&&(((dabs(((predictball.x)-(copyball.x))))<=(((((6.0)*(predictframe)))+(PLAYER_LENGTH)))))))&&(((((predictframe)-(1000.0)))<(shortPath))))){
shortPath=((predictframe)-(1000.0));
player.goodtime=frame;
double shift=(((predictball.x)<(copyball.x))?(((-(PLAYER_HALF_LENGTH)))-(3.0)):((PLAYER_HALF_LENGTH)+(3.0)));
player.attackX=((copyball.x)+(shift));
player.frontfram=((int)(((((frame)-(((dabs(((player.x)-(player.attackX))))/(6.0)))))/(2.0)))|(int)(0.0));
player.direction=(-(3.0));
userInput.yDirection=(-(1.0));
player.fancy=true;
player.secondX=((predictball.x)+((player.isPlayer2?(((-(PLAYER_HALF_LENGTH)))+(3.0)):((PLAYER_HALF_LENGTH)-(3.0)))));
if(((dabs(((player.secondX)-(flatX))))<=(PLAYER_HALF_LENGTH))){
player.secondX=((flatX)+((player.isPlayer2?((PLAYER_HALF_LENGTH)+(4.0)):(((-(PLAYER_HALF_LENGTH)))-(4.0)))));
}
player.secondattack=((((frame)+(predictframe)))+(1.0));
player.secondjump=false;

break;
}
}
}
}
if(((((((((((((((frame)>(20.0)))&&(((dabs(((copyball.x)-(GROUND_HALF_WIDTH))))<(61.0)))))&&(((playerYpredictNow(ctx,player,frame))!=(244.0)))))&&(((((((copyball.xVelocity)==(0.0)))||(isBallComingFromFrontForPlayer(ctx,player,copyball.xVelocity))))||(((((((((ball.y)>=(((((244.0)-(16.0)))-(PLAYER_HALF_LENGTH)))))&&(((ball.yVelocity)>((-(17.0)))))))&&(isBallComingFromBackForPlayer(ctx,player,ball.xVelocity))))&&(player.isCollisionWithBallHappened)))))))&&(((dabs(((((playerYpredictNow(ctx,player,frame))+(((PLAYER_HALF_LENGTH)/(4.0)))))-(copyball.y))))<=(((PLAYER_HALF_LENGTH)/(2.0)))))))&&(sameside(ctx,player,copyball.x))))&&(((dabs(((player.x)-(copyball.x))))<=(((((6.0)*(frame)))+(PLAYER_HALF_LENGTH))))))){
for(double direct=3.0;((direct)<(6.0));direct+=2.0){
auto predict=copyball.predict[(int)(direct)];
if(((samesideloss(ctx,theOtherPlayer,predict[(int)(((predict.length)-(1.0)))].x))&&(((((predict.length)<(shortPath)))||(((predict.length)==(shortPath))))))){
shortPath=((predict.length)-(1000.0));
player.goodtime=frame;
double shift=(player.isPlayer2?((PLAYER_HALF_LENGTH)+(5.0)):(((-(PLAYER_HALF_LENGTH)))-(5.0)));
player.attackX=((copyball.x)+(shift));
player.direction=direct;
player.fancy=true;
player.secondattack=(-(1.0));
userInput.yDirection=(-(1.0));

}
}
}
if(((((((((((playerYpredictNow(ctx,player,frame))!=(244.0)))&&(((dabs(((playerYpredictNow(ctx,player,frame))-(copyball.y))))<=(PLAYER_HALF_LENGTH)))))&&(((dabs(((playerYpredictNow(ctx,player,((frame)-(1.0))))-(ball.path[(int)(((frame)-(1.0)))].y))))>(PLAYER_HALF_LENGTH)))))&&(sameside(ctx,player,copyball.x))))&&(((dabs(((player.x)-(copyball.x))))<=(((((6.0)*(frame)))+(PLAYER_HALF_LENGTH))))))){
double flatX=0.0;
double dropX=0.0;
for(double direct=0.0;((ctx.capability.fancy)&&(((direct)<(6.0))));direct++){
if(((((shortPath)<(0.0)))&&(((player.direction)==(4.0))))){
break;
}
auto predict=copyball.predict[(int)(direct)];
for(double predictframe=1.0;((predictframe)<(((predict.length)-(1.0))));predictframe++){
auto predictball=predict[(int)(predictframe)];
if((!(sameside(ctx,player,predictball.x)))){
break;
}
if(((((((direct)==(2.0)))&&(((dabs(((predictball.x)-(GROUND_HALF_WIDTH))))<(NET_PILLAR_HALF_WIDTH)))))&&(((predictball.y)>(NET_PILLAR_TOP_BOTTOM_Y_COORD))))){
dropX=predictball.x;
}
if(((((direct)==(3.0)))&&(((dabs(((predictball.x)-(GROUND_HALF_WIDTH))))<(NET_PILLAR_HALF_WIDTH))))){
flatX=predictball.x;
}
if(((((((((((((((testflag)&&(((dmod((true_rand(ctx)),(10.0)))<(7.0)))))&&(((direct)==(3.0)))))&&(((playerYpredictLoopJump(ctx,player,((((frame)+(predictframe)))+(1.0))))==(228.0)))))&&(((dabs(((predictball.y)-(playerYpredictLoopJump(ctx,player,((((frame)+(predictframe)))+(1.0)))))))<=(PLAYER_HALF_LENGTH)))))&&(((dabs(((predict[(int)(((predictframe)-(1.0)))].y)-(playerYpredictLoopJump(ctx,player,((frame)+(predictframe)))))))>(PLAYER_HALF_LENGTH)))))&&(((dabs(((predictball.x)-(copyball.x))))<=(((((((6.0)*(predictframe)))+(PLAYER_LENGTH)))+(6.0)))))))&&(((((predictframe)-(10000.0)))<(shortPath))))){
shortPath=((predictframe)-(10000.0));
player.goodtime=frame;
double shift=(((predictball.x)<(copyball.x))?(((-(PLAYER_HALF_LENGTH)))+(9.0)):((PLAYER_HALF_LENGTH)-(9.0)));
player.attackX=((copyball.x)+(shift));
player.direction=direct;
userInput.yDirection=(-(1.0));
player.fancy=true;
player.secondX=((predictball.x)+((((player.isPlayer2?1.0:(-(1.0))))*(((int)(((dabs(((predictball.x)-(GROUND_HALF_WIDTH))))/(10.0)))|(int)(0.0))))));
player.secondattack=((((frame)+(predictframe)))+(1.0));
player.secondjump=true;

}
double drop_second=false;
if(((((((((((((((((testflag)&&(((dmod((true_rand(ctx)),(10.0)))<(7.0)))))&&(((direct)==(2.0)))))&&(((playerYpredictLoopJump(ctx,player,((((frame)+(predictframe)))+(1.0))))!=(244.0)))))&&(((dabs(((predictball.y)-(playerYpredictLoopJump(ctx,player,((((frame)+(predictframe)))+(1.0)))))))<=(PLAYER_HALF_LENGTH)))))&&(((dabs(((predict[(int)(((predictframe)-(1.0)))].y)-(playerYpredictLoopJump(ctx,player,((frame)+(predictframe)))))))>(PLAYER_HALF_LENGTH)))))&&(((dabs(((predictball.x)-(copyball.x))))<=(((((6.0)*(predictframe)))+(PLAYER_LENGTH)))))))&&(((((predictframe)-(100.0)))<(shortPath)))))&&((!(((((dabs(((predictball.x)-(GROUND_HALF_WIDTH))))>(20.0)))||(((predictball.y)>(176.0))))))))){
shortPath=((predictframe)-(100.0));
player.goodtime=frame;
double shift=(((predictball.x)<(copyball.x))?(((-(PLAYER_HALF_LENGTH)))+(3.0)):((PLAYER_HALF_LENGTH)-(3.0)));
player.attackX=((copyball.x)+(shift));
player.direction=direct;
userInput.yDirection=(-(1.0));
player.fancy=true;
player.secondX=((predictball.x)+((player.isPlayer2?((PLAYER_HALF_LENGTH)-(9.0)):(((-(PLAYER_HALF_LENGTH)))+(9.0)))));
player.secondattack=((((frame)+(predictframe)))+(1.0));
player.secondjump=true;
drop_second=true;

}
if(((((((((((((((testflag)&&(((dmod((true_rand(ctx)),(10.0)))<(7.0)))))&&(((direct)==(2.0)))))&&(((dropX)!=(0.0)))))&&(((frame)>(15.0)))))&&(((dabs(((predictball.y)-(playerYpredictNow(ctx,player,((((frame)+(predictframe)))+(1.0)))))))<=(PLAYER_HALF_LENGTH)))))&&(((dabs(((predictball.x)-(copyball.x))))<=(((((6.0)*(predictframe)))+(PLAYER_LENGTH)))))))&&(((((predictframe)-(100.0)))<=(shortPath))))){
shortPath=((predictframe)-(100.0));
player.goodtime=frame;
double shift=(((predictball.x)<(copyball.x))?(((-(PLAYER_HALF_LENGTH)))+(3.0)):((PLAYER_HALF_LENGTH)-(3.0)));
player.attackX=((copyball.x)+(shift));
player.direction=(isTargetInFrontOfOriginForPlayer(ctx,player,copyball.x,predictball.x)?direct:(-(direct)));
userInput.yDirection=(-(1.0));
player.fancy=true;
player.secondX=((predictball.x)+((player.isPlayer2?(((-(PLAYER_HALF_LENGTH)))+(3.0)):((PLAYER_HALF_LENGTH)-(3.0)))));
if(((dabs(((player.secondX)-(dropX))))<=(PLAYER_HALF_LENGTH))){
player.secondX=((dropX)+((player.isPlayer2?((PLAYER_HALF_LENGTH)+(4.0)):(((-(PLAYER_HALF_LENGTH)))-(4.0)))));
}
player.secondattack=((((frame)+(predictframe)))+(1.0));
player.secondjump=false;

break;
}
if(((((((((((((((((testflag)&&(((dmod((true_rand(ctx)),(10.0)))<(7.0)))))&&(((direct)==(3.0)))))&&(((frame)>(1.0)))))&&(((predictframe)>(3.0)))))&&(((dabs(((predictball.y)-(playerYpredictNow(ctx,player,((((frame)+(predictframe)))+(1.0)))))))<=(PLAYER_HALF_LENGTH)))))&&(((dabs(((copyball.x)-(GROUND_HALF_WIDTH))))<(((GROUND_HALF_WIDTH)-(6.0)))))))&&(((dabs(((predictball.x)-(copyball.x))))<=(((((6.0)*(predictframe)))+(PLAYER_LENGTH)))))))&&(((((predictframe)-(1000.0)))<=(shortPath))))){
shortPath=((predictframe)-(1000.0));
player.goodtime=frame;
double shift=(((predictball.x)<(copyball.x))?(((-(PLAYER_HALF_LENGTH)))+(9.0)):((PLAYER_HALF_LENGTH)-(9.0)));
player.attackX=((copyball.x)+(shift));
player.direction=(isTargetInFrontOfOriginForPlayer(ctx,player,copyball.x,predictball.x)?direct:(-(direct)));
userInput.yDirection=(-(1.0));
player.fancy=true;
player.secondX=((predictball.x)+((player.isPlayer2?(((-(PLAYER_HALF_LENGTH)))+(3.0)):((PLAYER_HALF_LENGTH)-(3.0)))));
if(((dabs(((player.secondX)-(flatX))))<=(PLAYER_HALF_LENGTH))){
player.secondX=((flatX)+((player.isPlayer2?((PLAYER_HALF_LENGTH)+(4.0)):(((-(PLAYER_HALF_LENGTH)))-(4.0)))));
}
player.secondattack=((((frame)+(predictframe)))+(1.0));
player.secondjump=false;

break;
}
if(((((((((((((dmod((true_rand(ctx)),(10.0)))<(6.0)))||(drop_second)))&&(((dabs(((predictball.y)-(playerYpredictNow(ctx,player,((((frame)+(predictframe)))+(1.0)))))))<=(PLAYER_HALF_LENGTH)))))&&(((dabs(((predict[(int)(((predictframe)-(1.0)))].y)-(playerYpredictNow(ctx,player,((frame)+(predictframe)))))))>(PLAYER_HALF_LENGTH)))))&&(((dabs(((predictball.x)-(copyball.x))))<=(((((((6.0)*(predictframe)))+(PLAYER_LENGTH)))+((((((dmod((direct),(2.0)))==(1.0)))||(((samesideloss(ctx,theOtherPlayer,predict[(int)(((predict.length)-(1.0)))].x))&&(((direct)>(0.0))))))?6.0:0.0))))))))&&(((((predictframe)-(100.0)))<=(shortPath))))){
shortPath=((predictframe)-(100.0));
player.goodtime=frame;
double shift=(((predictball.x)<(copyball.x))?(((-(PLAYER_HALF_LENGTH)))+((((dmod((direct),(2.0)))==(1.0))?9.0:3.0))):((PLAYER_HALF_LENGTH)-((((dmod((direct),(2.0)))==(1.0))?9.0:3.0))));
player.attackX=((copyball.x)+(shift));
player.direction=(isTargetInFrontOfOriginForPlayer(ctx,player,copyball.x,predictball.x)?direct:(-(direct)));
userInput.yDirection=(-(1.0));
player.fancy=true;
player.secondX=((predictball.x)+((player.isPlayer2?(((-(PLAYER_HALF_LENGTH)))+(9.0)):((PLAYER_HALF_LENGTH)-(9.0)))));
player.juke=false;
if(((((direct)==(1.0)))&&(((dabs(((predictball.x)-(GROUND_HALF_WIDTH))))<(40.0))))){
player.secondX=((predictball.x)+((player.isPlayer2?PLAYER_HALF_LENGTH:(-(PLAYER_HALF_LENGTH)))));
player.juke=true;
}
player.secondattack=((((frame)+(predictframe)))+(1.0));
player.secondjump=false;

break;
}
}
}
if(((shortPath)>((-(1.0))))){
if(((((((((player.secondattack)<(0.0)))&&(samesideloss(ctx,player,ball.expectedLandingPointX))))&&(((dabs(((player.x)-(ball.expectedLandingPointX))))>(((((ball.path.length)*(6.0)))+(PLAYER_HALF_LENGTH)))))))&&((!(cancatch(ctx,player,ball)))))){
for(double direct=0.0;((direct)<(6.0));direct++){
auto predict=copyball.predict[(int)(direct)];
if(((((samesideloss(ctx,theOtherPlayer,predict[(int)(((predict.length)-(1.0)))].x))||(((predict.length)>(20.0)))))&&(((((predict.length)<(shortPath)))||(((((predict.length)==(shortPath)))&&(((dmod((true_rand(ctx)),(2.0)))<(1.0))))))))){
shortPath=predict.length;
player.goodtime=frame;
player.attackX=copyball.x;
player.direction=direct;
player.secondattack=(-(1.0));
userInput.yDirection=(-(1.0));

}
}
}else {
for(double direct=0.0;((direct)<(6.0));direct++){
if(((direct)==(1.0))){
continue;
}
if((((((((((!(ctx.capability.early_ball)))&&(((direct)<(4.0)))))&&(((player.state)==(0.0)))))&&(((frame)<(((10.0)+(dmod((true_rand(ctx)),(6.0)))))))))&&(((theOtherPlayer.yVelocity)>((-(1.0))))))){
continue;
}
auto predict=copyball.predict[(int)(direct)];
if(((direct)==(0.0))){
if(((((dabs(((copyball.x)-(GROUND_HALF_WIDTH))))>(50.0)))&&(((dabs(((copyball.x)-(GROUND_HALF_WIDTH))))<=(144.0))))){
continue;
}
}
if(((((predict.length)>(((20.0)+(dmod((true_rand(ctx)),(20.0)))))))&&(((((theOtherPlayer.yVelocity)>((-(1.0)))))||(((dabs(((copyball.x)-(GROUND_HALF_WIDTH))))>(72.0))))))){
continue;
}
if(((((dabs(((copyball.x)-(GROUND_HALF_WIDTH))))>(120.0)))&&(((direct)>(0.0))))){
continue;
}
if(((((((testflag)&&(((dmod((true_rand(ctx)),(10.0)))<(6.0)))))&&(samesideloss(ctx,theOtherPlayer,predict[(int)(((predict.length)-(1.0)))].x))))&&(((((predict.length)<(shortPath)))||(((((predict.length)==(shortPath)))&&(((dmod((true_rand(ctx)),(2.0)))<(1.0))))))))){
shortPath=predict.length;
player.goodtime=frame;
double shift=(player.isPlayer2?(((-(PLAYER_HALF_LENGTH)))+((((dmod((direct),(2.0)))==(1.0))?15.0:9.0))):((PLAYER_HALF_LENGTH)-((((dmod((direct),(2.0)))==(1.0))?15.0:9.0))));
player.attackX=((copyball.x)+(shift));
player.direction=direct;
player.secondattack=(-(1.0));
userInput.yDirection=(-(1.0));


}
}
}
}
}
}
}
}
}
if(((((((((((((((((ctx.capability.diving)&&(((player.state)<(3.0)))))&&(((player.goodtime)<(0.0)))))&&(((player.secondattack)<(0.0)))))&&(((ball.path.length)<(12.0)))))&&(areBallAndExpectedLandingOnSameSideOfPlayer(ctx,player,ball.x,ball.expectedLandingPointX))))&&(sameside(ctx,player,ball.expectedLandingPointX))))&&(((dabs(((player.x)-(ball.expectedLandingPointX))))>(((((ball.path.length)*(6.0)))+(PLAYER_HALF_LENGTH)))))))&&((!(cancatch(ctx,player,ball)))))){
diving=true;

}
}
if(((player.goodtime)>((-(1.0))))){
virtualExpectedLandingPointX=player.attackX;
}
if(((player.frontfram)>(0.0))){
virtualExpectedLandingPointX=GROUND_HALF_WIDTH;
player.frontfram-=1.0;
}
if(((((player.secondattack)>((-(1.0)))))&&(((player.goodtime)<(0.0))))){
virtualExpectedLandingPointX=player.secondX;
}
if(((dabs(((player.x)-(virtualExpectedLandingPointX))))>(3.0))){
if(((player.x)<(virtualExpectedLandingPointX))){
userInput.xDirection=1.0;
}else {
userInput.xDirection=(-(1.0));
}
}
if(diving){
userInput.powerHit=1.0;
diving=false;
}
if(((((((((((((player.secondattack)>(0.0)))&&(((player.state)==(2.0)))))&&((!(player.isCollisionWithBallHappened)))))&&(((player.direction)<(2.0)))))&&(((ball.yVelocity)<((-(27.0)))))))&&(((dabs(((playerYpredictNow(ctx,player,0.0))-(ball.y))))<=(PLAYER_HALF_LENGTH))))){
userInput.xDirection=0.0;
userInput.yDirection=(-(1.0));
player.goodtime=(-(1.0));
player.secondattack=(-(1.0));
player.fancy=false;
player.juke=false;
player.secondjump=false;
player.frontfram=(-(1.0));
}
if(((((((((((((((((player.secondattack)>((-(1.0)))))&&(((player.state)==(2.0)))))&&((!(player.isCollisionWithBallHappened)))))&&(((userInput.xDirection)==(0.0)))))&&((player.isPlayer2?((ball.xVelocity)==(20.0)):((ball.xVelocity)==((-(20.0))))))))&&(((dabs(((player.x)-(GROUND_HALF_WIDTH))))<(((PLAYER_HALF_LENGTH)+(25.0)))))))&&(((dabs(((player.x)-(ball.x))))<=(PLAYER_HALF_LENGTH)))))&&(((dabs(((playerYpredictNow(ctx,player,0.0))-(ball.y))))<=(PLAYER_HALF_LENGTH))))){
userInput.xDirection=(player.isPlayer2?1.0:(-(1.0)));

}
if(((((player.goodtime)==(0.0)))||(((((((((player.state)>(0.0)))&&(((player.yVelocity)<(17.0)))))&&((!(((((player.yVelocity)==(16.0)))&&(((player.y)==(244.0)))))))))&&(((player.secondattack)==(0.0))))))){
userInput.powerHit=1.0;
if((!(player.fancy))){
auto copyball=ball.path[(int)(0.0)];
if(((player.secondattack)==(0.0))){
double shortPath=100.0;
double newdirect=(-(1.0));
for(double direct=0.0;(((((!(player.juke)))&&(ctx.capability.fancy)))&&(((direct)<(6.0))));direct++){
if(((((dabs(((ball.x)-(player.x))))>(PLAYER_HALF_LENGTH)))&&(((dmod((direct),(2.0)))==(0.0))))){
continue;
}
if(((dabs(((ball.x)-(player.x))))>(((PLAYER_HALF_LENGTH)+(6.0))))){
continue;
}
if(((dmod((true_rand(ctx)),(10.0)))<(1.0))){
continue;
}
auto predict=copyball.predict[(int)(direct)];
for(double predictframe=1.0;((predictframe)<(((predict.length)-(1.0))));predictframe++){
auto predictball=predict[(int)(predictframe)];
if((!(sameside(ctx,player,predictball.x)))){
break;
}
if(((((((((((((((direct)==(2.0)))&&(((playerYpredictLoopJump(ctx,player,((predictframe)+(1.0))))!=(244.0)))))&&(((dabs(((predictball.y)-(playerYpredictLoopJump(ctx,player,((predictframe)+(1.0)))))))<=(PLAYER_HALF_LENGTH)))))&&(((dabs(((predict[(int)(((predictframe)-(1.0)))].y)-(playerYpredictLoopJump(ctx,player,predictframe)))))>(PLAYER_HALF_LENGTH)))))&&(((dabs(((predictball.x)-(player.x))))<=(((((((6.0)*(predictframe)))+(PLAYER_HALF_LENGTH)))+(6.0)))))))&&(((((predictframe)-(100.0)))<(shortPath)))))&&((!(((((dabs(((predictball.x)-(GROUND_HALF_WIDTH))))>(20.0)))||(((predictball.y)>(176.0))))))))){
shortPath=((predictframe)-(100.0));
player.goodtime=0.0;
double shift=(((predictball.x)<(copyball.x))?(((-(PLAYER_HALF_LENGTH)))+(3.0)):((PLAYER_HALF_LENGTH)-(3.0)));
player.attackX=((copyball.x)+(shift));
player.direction=direct;
player.secondX=((predictball.x)+((player.isPlayer2?(((-(PLAYER_HALF_LENGTH)))+(9.0)):((PLAYER_HALF_LENGTH)-(9.0)))));
player.secondattack=((predictframe)+(1.0));
player.secondjump=true;

}
if(((((((((dabs(((predictball.y)-(playerYpredictNow(ctx,player,((predictframe)+(1.0)))))))<=(PLAYER_HALF_LENGTH)))&&(((dabs(((predict[(int)(((predictframe)-(1.0)))].y)-(playerYpredictNow(ctx,player,predictframe)))))>(PLAYER_HALF_LENGTH)))))&&(((dabs(((predictball.x)-(player.x))))<=(((((((6.0)*(predictframe)))+(PLAYER_HALF_LENGTH)))+(6.0)))))))&&(((((predictframe)-(100.0)))<=(shortPath))))){
if(((((shortPath)<(0.0)))&&(((((((direct)==(2.0)))||(((direct)==(3.0)))))||(((newdirect)==(4.0))))))){
break;
}
shortPath=((predictframe)-(100.0));
player.goodtime=0.0;
double shift=(((predictball.x)<(copyball.x))?(((-(PLAYER_HALF_LENGTH)))+((((dmod((direct),(2.0)))==(1.0))?9.0:3.0))):((PLAYER_HALF_LENGTH)-((((dmod((direct),(2.0)))==(1.0))?9.0:3.0))));
player.attackX=((copyball.x)+(shift));
player.direction=(isTargetInFrontOfOriginForPlayer(ctx,player,copyball.x,predictball.x)?direct:(-(direct)));
newdirect=dabs(direct);
player.secondX=((predictball.x)+((player.isPlayer2?(((-(PLAYER_HALF_LENGTH)))+(9.0)):((PLAYER_HALF_LENGTH)-(9.0)))));
player.juke=false;
if(((((direct)==(1.0)))&&(((dabs(((predictball.x)-(GROUND_HALF_WIDTH))))<(40.0))))){
player.secondX=((predictball.x)+((player.isPlayer2?PLAYER_HALF_LENGTH:(-(PLAYER_HALF_LENGTH)))));
player.juke=true;
}
player.secondattack=((predictframe)+(1.0));
player.secondjump=false;

break;
}
}
}
if(((shortPath)>((-(1.0))))){
double lastdirection=player.direction;
player.direction=1.0;
for(double direct=0.0;((direct)<(6.0));direct++){
if(((((dabs(((ball.x)-(player.x))))>(PLAYER_HALF_LENGTH)))&&(((dmod((direct),(2.0)))==(0.0))))){
continue;
}
auto predict=copyball.predict[(int)(direct)];
if(samesideloss(ctx,theOtherPlayer,predict[(int)(((predict.length)-(1.0)))].x)){
if(((predict.length)<(shortPath))){
player.direction=direct;
shortPath=predict.length;
}else if(((((predict.length)==(shortPath)))&&(((dmod((true_rand(ctx)),(2.0)))<(1.0))))){
player.direction=direct;
shortPath=predict.length;
}
if(((((dabs(((ball.x)-(GROUND_HALF_WIDTH))))>(120.0)))&&(((direct)==(3.0))))){
player.direction=1.0;
}

}
}
if(((((((lastdirection)==(0.0)))&&(((theOtherPlayer.state)>(0.0)))))&&(((player.direction)>(3.0))))){
if(((dabs(((ball.x)-(player.x))))>(PLAYER_HALF_LENGTH))){
player.direction=1.0;
}else {
player.direction=0.0;
}

}
if(((((player.yVelocity)<((-(10.0)))))&&(((player.direction)<(4.0))))){
if(((((dabs(((ball.x)-(player.x))))>(PLAYER_HALF_LENGTH)))||(((dabs(((ball.x)-(GROUND_HALF_WIDTH))))>(72.0))))){
player.direction=1.0;
}else {
player.direction=0.0;
}

}
if(((((player.direction)==(3.0)))&&(canblockOtherPlayer(ctx,theOtherPlayer,copyball.predict[(int)(3.0)])))){
if(((((dabs(((ball.x)-(player.x))))>(PLAYER_HALF_LENGTH)))||(((dabs(((ball.x)-(GROUND_HALF_WIDTH))))>(72.0))))){
player.direction=1.0;
}else {
player.direction=0.0;
}

}
}
if(((player.juke)&&(((player.secondattack)==(0.0))))){

if(((((((dmod((true_rand(ctx)),(10.0)))<(5.0)))||(((ball.x)==(GROUND_HALF_WIDTH)))))&&((!(((((((theOtherPlayer.state)>(0.0)))&&(((dabs(((theOtherPlayer.x)-(GROUND_HALF_WIDTH))))<(72.0)))))&&(((theOtherPlayer.yVelocity)<(10.0))))))))){
player.direction=(-(3.0));
}
player.juke=false;
}
}else {
auto org=copyball.predict[(int)(player.direction)];
if(((((((player.y)<=(theOtherPlayer.y)))&&(((dabs(((theOtherPlayer.x)-(org[(int)(((org.length)-(1.0)))].x))))<=(((((org.length)*(6.0)))+(PLAYER_HALF_LENGTH)))))))&&(((dmod((true_rand(ctx)),(10.0)))<(2.0))))){
double farthest=0.0;
for(double direct=0.0;((direct)<(6.0));direct++){
if(((((dabs(((player.x)-(ball.x))))>(PLAYER_HALF_LENGTH)))&&(((dmod((direct),(2.0)))==(0.0))))){
continue;
}
auto predict=copyball.predict[(int)(direct)];
double far=dabs(((theOtherPlayer.x)-(predict[(int)(((predict.length)-(1.0)))].x)));
if(((((((predict.length)<(50.0)))&&(samesideloss(ctx,theOtherPlayer,predict[(int)(((predict.length)-(1.0)))].x))))&&(((far)>=(farthest))))){
farthest=far;
player.direction=direct;

}
}
}
if(((((((ctx.capability.anti_block)&&(((theOtherPlayer.state)<(3.0)))))&&(((((player.yVelocity)<(0.0)))||(((dabs(((ball.x)-(GROUND_HALF_WIDTH))))>(144.0)))))))&&(((dabs(((theOtherPlayer.x)-(GROUND_HALF_WIDTH))))<(144.0))))){
double canbypass=false;
double short_path=1000.0;
if(((((player.direction)==(3.0)))||(canblockOtherPlayer(ctx,theOtherPlayer,copyball.predict[(int)(player.direction)])))){
for(double direct=0.0;((direct)<(6.0));direct++){
if(((((dabs(((player.x)-(ball.x))))>(PLAYER_HALF_LENGTH)))&&(((dmod((direct),(2.0)))==(0.0))))){
continue;
}
if(((((((theOtherPlayer.y)>=(((244.0)-(16.0)))))&&(((player.yVelocity)<((-(10.0)))))))&&(((direct)==(3.0))))){
continue;
}
auto predict=copyball.predict[(int)(direct)];
if(((((samesideloss(ctx,theOtherPlayer,predict[(int)(((predict.length)-(1.0)))].x))&&(((predict.length)<=(short_path)))))&&((!(canblockOtherPlayer(ctx,theOtherPlayer,predict)))))){
double shouldChoose=((((predict.length)<(short_path)))||(((((predict.length)==(short_path)))&&(((dmod((true_rand(ctx)),(2.0)))<(1.0))))));
if(shouldChoose){
short_path=predict.length;
player.direction=direct;
canbypass=true;
}
}
}
}else {
canbypass=true;
}
if((!(canbypass))){
player.direction=2.0;
userInput.powerHit=0.0;

}
}
if((((((((!(ctx.capability.block)))&&(ball.isPowerHit)))&&(isBallComingFromFrontForPlayer(ctx,player,ball.xVelocity))))&&(((dabs(((ball.x)-(GROUND_HALF_WIDTH))))<(72.0))))){
userInput.powerHit=0.0;
}
}
}else {
if(((((player.direction)==(0.0)))&&(((dabs(((player.x)-(player.secondX))))>(((((((6.0)*(player.secondattack)))+(PLAYER_LENGTH)))-(9.0))))))){
userInput.powerHit=0.0;
player.secondattack=(-(1.0));

}
player.fancy=false;
}



if(((player.direction)==(0.0))){
userInput.yDirection=(-(1.0));
userInput.xDirection=0.0;
}
if(((player.direction)==(1.0))){
userInput.yDirection=(-(1.0));
userInput.xDirection=(((userInput.xDirection)==(0.0))?(player.isPlayer2?(-(1.0)):1.0):userInput.xDirection);
}
if(((player.direction)==((-(1.0))))){
userInput.yDirection=(-(1.0));
userInput.xDirection=(((userInput.xDirection)==(0.0))?(player.isPlayer2?1.0:(-(1.0))):userInput.xDirection);
}
if(((((player.direction)==(2.0)))||(((player.direction)==((-(2.0))))))){
userInput.yDirection=0.0;
userInput.xDirection=0.0;
}
if(((player.direction)==(3.0))){
userInput.yDirection=0.0;
userInput.xDirection=(((userInput.xDirection)==(0.0))?(player.isPlayer2?(-(1.0)):1.0):userInput.xDirection);
}
if(((player.direction)==((-(3.0))))){
userInput.yDirection=0.0;
userInput.xDirection=(((userInput.xDirection)==(0.0))?(player.isPlayer2?1.0:(-(1.0))):userInput.xDirection);
}
if(((((player.direction)==(4.0)))||(((player.direction)==((-(4.0))))))){
userInput.yDirection=1.0;
userInput.xDirection=0.0;
}
if(((player.direction)==(5.0))){
userInput.yDirection=1.0;
userInput.xDirection=(((userInput.xDirection)==(0.0))?(player.isPlayer2?(-(1.0)):1.0):userInput.xDirection);
}
if(((player.direction)==((-(5.0))))){
userInput.yDirection=1.0;
userInput.xDirection=(((userInput.xDirection)==(0.0))?(player.isPlayer2?1.0:(-(1.0))):userInput.xDirection);
}
}
player.goodtime-=1.0;
player.secondattack-=1.0;
}
if(((player.tactics)==(3.0))){
serve_move(ctx,player.serve,player,ball,theOtherPlayer,userInput);
if(((player.serve.framesLeft)<((-(1000.0))))){
player.tactics=0.0;
}
}
}
