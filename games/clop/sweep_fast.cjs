'use strict';
// Same SAP ordering and narrowPhase calls as the original. Static/static
// pairs are unconditionally rejected by Nape; skip their list nodes in O(1).
function install(zpp,mode=1){
 const flags=zpp.util.ZPP_Flags,STATIC=flags.id_BodyType_STATIC,DYNAMIC=flags.id_BodyType_DYNAMIC;
 const proto=zpp.space.ZPP_SweepPhase.prototype;
 const original=proto.broadphase;
 proto.broadphase=function(){
  if(this.list==null)return;
  this.sync_broadphase_fast();
  const order=this._clopOrder||(this._clopOrder=[]);order.length=0;
  let minx=Infinity,miny=Infinity,maxx=-Infinity,maxy=-Infinity,finite=true;
  if(mode>=2)for(let candidate=this.list;candidate!=null;candidate=candidate.next){
   if(candidate.shape.body.type===STATIC)continue;
   const a=candidate.aabb;
   finite=finite&&Number.isFinite(a.minx)&&Number.isFinite(a.miny)&&Number.isFinite(a.maxx)&&Number.isFinite(a.maxy);
   minx=Math.min(minx,a.minx);miny=Math.min(miny,a.miny);maxx=Math.max(maxx,a.maxx);maxy=Math.max(maxy,a.maxy);
  }
  // A static shape outside the union bounding box of all non-static shapes
  // cannot pass the original X/Y tests. Keep original order of every survivor.
  for(let node=this.list;node!=null;node=node.next){const a=node.aabb;
   if(mode<2||!finite||node.shape.body.type!==STATIC||!(a.minx>maxx||a.maxx<minx||a.miny>maxy||a.maxy<miny))order.push(node);
  }
  let next=null;
  for(let i=order.length-1;i>=0;i--){const node=order[i];node._clopRank=i;node._clopNextDynamic=next;if(node.shape.body.type!==STATIC)next=node;}
  for(let outer=0;outer<order.length;outer++){const d1=order[outer];
   const s1=d1.shape,b1=s1.body,isStatic=b1.type===STATIC,bottom=d1.aabb.maxx;
   for(let d2=isStatic?d1._clopNextDynamic:order[outer+1];d2!=null;d2=isStatic?d2._clopNextDynamic:order[d2._clopRank+1]){
    if(d2.aabb.minx>bottom)break;
    const s2=d2.shape,b2=s2.body;
    if(b2===b1||(b1.type===STATIC&&b2.type===STATIC)||(b1.component.sleeping&&b2.component.sleeping))continue;
    if(s1.aabb.intersectY(s2.aabb))this.space.narrowPhase(s1,s2,b1.type!==DYNAMIC||b2.type!==DYNAMIC);
   }
  }
 };
 if(process.env.CLOP_SWEEP_AUDIT==='1'){
  const optimized=proto.broadphase;
  proto.broadphase=function(){
   if(this.list==null)return optimized.call(this);
   const sync=this.sync_broadphase_fast,narrow=this.space.narrowPhase,expected=[],actual=[];
   sync.call(this);this.sync_broadphase_fast=()=>{};
   try{
    this.space.narrowPhase=(a,b,flag)=>expected.push([a,b,flag]);original.call(this);
    this.space.narrowPhase=(a,b,flag)=>actual.push([a,b,flag]);optimized.call(this);
    if(expected.length!==actual.length||expected.some((p,i)=>p.some((v,j)=>v!==actual[i][j])))throw Error('CLOP sweep candidate order mismatch');
    this.space.narrowPhase=narrow;return optimized.call(this);
   }finally{this.space.narrowPhase=narrow;this.sync_broadphase_fast=sync;}
  };
 }
 // Scratch references must not extend lifetimes after a Space is cleared.
 const clear=proto.clear;proto.clear=function(){if(this._clopOrder)this._clopOrder.length=0;return clear.call(this);};
}
module.exports={install};
