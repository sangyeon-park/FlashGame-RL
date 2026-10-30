// One original Nape world per CUDA thread. Every solver operation and every
// object/list mutation executes here. Resumable instruction slices bound kernel
// duration on a Windows display GPU; they never fall back to host physics.
typedef unsigned long long V;
const V UNDEF=0xfffb000000000000ULL,NUL=0xfffc000000000000ULL;
__device__ unsigned tag(V v){return v>>48;}
__device__ V tagged(unsigned t,V x=0){return ((V)t<<48)|x;}
__device__ V num(double d){return isnan(d)?0x7ff8000000000000ULL:(V)__double_as_longlong(d);}
__device__ double number(V v){unsigned t=tag(v);return t==0xfffd?(double)(v&1):t==0xfffc?0.:t>=0xfff6?__longlong_as_double(0x7ff8000000000000ULL):__longlong_as_double(v);}
__device__ bool truth(V v){unsigned t=tag(v);if(t==0xfffb||t==0xfffc)return false;if(t==0xfffd)return (v&1)!=0;if(t==0xfffa)return (v&0xffffffffffffULL)!=STR_EMPTY;if(t>=0xfff6)return true;double x=number(v);return x!=0.&&!isnan(x);}
__device__ V boolean(bool b){return tagged(0xfffd,b);}
__device__ int integer(V v){double x=number(v);if(!isfinite(x)||x==0.)return 0;return (int)(unsigned int)(long long)fmod(trunc(x),4294967296.);}
__device__ int objectid(V v){return tag(v)==0xfff9?(int)v:0;}
struct VM {
 V *keys,*values,*regs,*frames,*caps;int *heads,*status,*links,*marks,*queue;const int *code,*funcs;const V *constants;
 int hashcap,objcap,regcap,framecap,globalid,rootid;
 __device__ void fail(int kind,int detail=0){if(status[0]>=0){status[0]=-kind;status[4]=detail;}}
 __device__ unsigned slot(V key){V h=key*0x9e3779b97f4a7c15ULL;return (unsigned)((h^(h>>32))&(hashcap-1));}
 __device__ V own(int obj,int prop,bool *found=0){
  if(heads[obj*8+1]==2&&prop>=ARRAY_BASE&&prop-ARRAY_BASE>=heads[obj*8+5]){if(found)*found=false;return UNDEF;}
  V key=((V)obj<<20)+(unsigned)(prop+1);unsigned i=slot(key);
  for(int j=0;j<hashcap;j++,i=(i+1)&(hashcap-1)){V k=keys[i];if(k==key){if(found)*found=true;return values[i];}if(k==0){if(found)*found=false;return UNDEF;}}
  if(found)*found=false;return UNDEF;
 }
 __device__ V get(V object,int prop){
  int id=objectid(object);if(!id){fail(2,prop);return UNDEF;}
  if(heads[id*8+1]==2&&prop==KEY_LENGTH)return num(heads[id*8+5]);
  int current=id;while(current){bool found;V v=own(current,prop,&found);if(found)return v;current=heads[current*8];}
  if(prop==KEY_CALL)return tagged(0xfff7,NATIVE_CALL);
  if(prop==KEY_APPLY)return tagged(0xfff7,NATIVE_APPLY);
  if(prop==KEY_HASOWN)return tagged(0xfff7,NATIVE_HASOWN);
  return UNDEF;
 }
 __device__ void set(V object,int prop,V v){
  int id=objectid(object);if(!id){fail(3,prop);return;}
  if(heads[id*8+1]==2&&prop==KEY_LENGTH){
   int length=integer(v);if(length<0){fail(21,length);return;}
   if(length<heads[id*8+5]){int link=heads[id*8+6];while(link){int at=link-1,p=(int)(keys[at]&0xfffff)-1;if(p>=ARRAY_BASE&&p-ARRAY_BASE>=length)values[at]=UNDEF;link=links[at];}}
   heads[id*8+5]=length;return;
  }
  V key=((V)id<<20)+(unsigned)(prop+1);unsigned i=slot(key);int tomb=-1;
  for(int j=0;j<hashcap;j++,i=(i+1)&(hashcap-1)){V k=keys[i];if(k==0xffffffffffffffffULL&&tomb<0)tomb=i;if(k==key||k==0){if(k==0){if(tomb>=0)i=tomb;links[i]=heads[id*8+6];heads[id*8+6]=i+1;}keys[i]=key;values[i]=v;
    if(heads[id*8+1]==2&&prop>=ARRAY_BASE&&prop-ARRAY_BASE>=heads[id*8+5])heads[id*8+5]=prop-ARRAY_BASE+1;return;}}
  // A long run can leave no never-used slot, even while collection has freed
  // many properties. Reuse a tombstone after the complete duplicate-key search.
  if(tomb>=0){keys[tomb]=key;values[tomb]=v;links[tomb]=heads[id*8+6];heads[id*8+6]=tomb+1;
   if(heads[id*8+1]==2&&prop>=ARRAY_BASE&&prop-ARRAY_BASE>=heads[id*8+5])heads[id*8+5]=prop-ARRAY_BASE+1;return;}
  fail(1);
 }
 __device__ V alloc(int kind=0,int proto=0){int id;if(status[7]){id=status[7];status[7]=heads[id*8+7];}else id=status[1]++;if(id>=objcap){fail(4,id);return NUL;}int *h=heads+id*8;for(int i=0;i<8;i++)h[i]=0;h[0]=proto;h[1]=kind;return tagged(0xfff9,id);}
 __device__ int key(V v){if(tag(v)==0xfffa)return (int)v;double n=number(v);if(isfinite(n)&&n>=0&&n<ARRAY_BASE&&n==floor(n))return ARRAY_BASE+(int)n;fail(5);return 0;}
 __device__ V deref(V v){int i=0;while(tag(v)==0xfffe&&i++<32)v=regs[(int)v];return v;}
 __device__ V cap(V closure,int index,bool reference=false){
  V v;if(tag(closure)==0xfff6){int at=(closure&0xffffffffffffULL)>>16;v=caps[at+index];}
  else if(tag(closure)==0xfff8){int at=(closure&0xffffffffffffULL)>>16;v=regs[at+index];}
  else {int id=objectid(closure);v=caps[heads[id*8+3]+index];}
  return reference?v:deref(v);
 }
 __device__ bool equality(V a,V b,bool strict){
  unsigned ta=tag(a),tb=tag(b);if(!strict&&((ta==0xfffb&&tb==0xfffc)||(ta==0xfffc&&tb==0xfffb)))return true;
  if((ta==0xfffb||ta==0xfffc||tb==0xfffb||tb==0xfffc)&&ta!=tb)return false;
  if(ta>=0xfff6||tb>=0xfff6){if(ta==tb)return a==b;if(!strict&&(ta==0xfffd||tb==0xfffd||ta==0xfffc||tb==0xfffc))return number(a)==number(b);return false;}
  return number(a)==number(b);
 }
 __device__ V binary(int op,V a,V b){
  double x=number(a),y=number(b);int i=integer(a),j=integer(b);
  switch(op){
   case 0:if(tag(a)==0xfffa||tag(b)==0xfffa){fail(6);return UNDEF;}return num(x+y);
   case 1:return num(x-y);case 2:return num(x*y);case 3:return num(x/y);case 4:return num(fmod(x,y));
   case 5:return boolean(x<y);case 6:return boolean(x<=y);case 7:return boolean(x>y);case 8:return boolean(x>=y);
   case 9:return boolean(equality(a,b,false));case 10:return boolean(!equality(a,b,false));case 11:return boolean(equality(a,b,true));case 12:return boolean(!equality(a,b,true));
   case 13:return num(i&j);case 14:return num(i|j);case 15:return num(i^j);case 16:return num(i<<(j&31));case 17:return num(i>>(j&31));case 18:return num((unsigned)i>>(j&31));
   case 19:{int o=objectid(a),c=objectid(b);if(!o||!c)return boolean(false);int p=objectid(get(b,KEY_PROTOTYPE));o=heads[o*8];while(o){if(o==p)return boolean(true);o=heads[o*8];}return boolean(false);}
   case 20:{int o=objectid(b),p=key(a);while(o){bool found;own(o,p,&found);if(found)return boolean(true);o=heads[o*8];}return boolean(false);}
  }fail(7,op);return UNDEF;
 }
 __device__ V unary(int op,V a){switch(op){
  case 0:return boolean(!truth(a));case 1:return num(-number(a));case 2:return num(number(a));case 3:return num(~integer(a));
  case 4:{int t=tag(a),s=STR_NUMBER;if(t==0xfffb)s=STR_UNDEFINED;else if(t==0xfffd)s=STR_BOOLEAN;else if(t==0xfffa)s=STR_STRING;else if(t==0xfffc)s=STR_OBJECT;else if(t==0xfff9){int k=heads[objectid(a)*8+1];s=(k==1||k==3||k==4)?STR_FUNCTION:STR_OBJECT;}else if(t==0xfff6||t==0xfff7||t==0xfff8)s=STR_FUNCTION;return tagged(0xfffa,s);}
  case 5:return UNDEF;default:fail(8,op);return UNDEF;
 }}
 __device__ V native(int n,V receiver,V *a,int count){
  double x=count?number(a[0]):0.,y=count>1?number(a[1]):0.;
  switch(n){
   case 1:return num(sin(x));case 2:return num(cos(x));case 3:return num(tan(x));case 4:return num(asin(x));case 5:return num(acos(x));case 6:return num(atan(x));case 7:return num(atan2(x,y));case 8:return num(exp(x));case 9:return num(log(x));case 10:return num(sqrt(x));case 11:return num(fabs(x));
   case 12:{double r=__longlong_as_double(0x7ff0000000000000ULL);for(int k=0;k<count;k++){double v=number(a[k]);if(isnan(v))return num(v);r=fmin(r,v);}return num(r);}
   case 13:{double r=-__longlong_as_double(0x7ff0000000000000ULL);for(int k=0;k<count;k++){double v=number(a[k]);if(isnan(v))return num(v);r=fmax(r,v);}return num(r);}
   case 14:return num(floor(x));case 15:return num(ceil(x));case 16:return num(floor(x+.5));case 17:return num(pow(x,y));case 18:return boolean(isnan(x));case 19:return boolean(isfinite(x));
   case 20:{int bits=__float_as_int((float)x);bits=0x5f3759df-(bits>>1);double v=(double)__int_as_float(bits);return num(v*(1.5-.5*x*v*v));}
   case 21:{V f=alloc(3);set(f,KEY_SCOPE,a[0]);set(f,KEY_METHOD,a[1]);return f;}
   case 22:{bool found=false;V obj=count>1?a[0]:receiver;int p=key(count>1?a[1]:a[0]);own(objectid(obj),p,&found);return boolean(found);}
   case 23:{int id=objectid(receiver);int len=heads[id*8+5];for(int k=0;k<count;k++)set(receiver,ARRAY_BASE+len+k,a[k]);return num(len+count);}
   case 24:{int id=objectid(receiver),len=heads[id*8+5];if(!len)return UNDEF;V v=own(id,ARRAY_BASE+len-1);set(receiver,ARRAY_BASE+len-1,UNDEF);heads[id*8+5]=len-1;return v;}
   case 25:{int id=objectid(receiver),len=heads[id*8+5],start=(int)x;if(start<0)start=len+start;if(start<0)start=0;if(start>len)start=len;int del=count>1?(int)y:len-start;if(del<0)del=0;if(del>len-start)del=len-start;
    V removed=alloc(2,ARRAY_PROTO);for(int k=0;k<del;k++)set(removed,ARRAY_BASE+k,own(id,ARRAY_BASE+start+k));int insert=count>2?count-2:0;
    if(insert>del){for(int k=len-1;k>=start+del;k--)set(receiver,ARRAY_BASE+k+insert-del,own(id,ARRAY_BASE+k));}
    else {for(int k=start+del;k<len;k++)set(receiver,ARRAY_BASE+k+insert-del,own(id,ARRAY_BASE+k));}
    for(int k=0;k<insert;k++)set(receiver,ARRAY_BASE+start+k,a[k+2]);set(receiver,KEY_LENGTH,num(len-del+insert));return removed;
   }
   case 26:{int id=objectid(receiver),len=heads[id*8+5],start=count?(int)x:0,end=count>1?(int)y:len;if(start<0)start+=len;if(end<0)end+=len;start=max(0,min(len,start));end=max(start,min(len,end));V out=alloc(2,ARRAY_PROTO);for(int k=start;k<end;k++)set(out,ARRAY_BASE+k-start,own(id,ARRAY_BASE+k));return out;}
   case 27:{int id=objectid(receiver),len=heads[id*8+5];for(int k=0;k<len;k++)if(equality(own(id,ARRAY_BASE+k),a[0],true))return num(k);return num(-1);}
   case 30:{V out=alloc(2,ARRAY_PROTO);if(count==1&&tag(a[0])<0xfff7)heads[objectid(out)*8+5]=integer(a[0]);else for(int k=0;k<count;k++)set(out,ARRAY_BASE+k,a[k]);return out;}
   case 31:return count&&objectid(a[0])?a[0]:alloc();case 32:return num(x);case 33:return boolean(count&&truth(a[0]));
   default:fail(9,n);return UNDEF;
  }
 }
 __device__ void invoke(V fn,V receiver,int argbase,int argc,int returnreg,V newobj,int depth){
  V scratch[32];bool copied=false;
  for(int pass=0;pass<8;pass++){
   int t=tag(fn),id=objectid(fn),kind=id?heads[id*8+1]:-1,code=id?heads[id*8+2]:-1;
   if(kind==3){receiver=get(fn,KEY_SCOPE);fn=get(fn,KEY_METHOD);continue;}
   int n=t==0xfff7?(int)fn:kind==4?code:-1;
   if(n==NATIVE_CALL||n==NATIVE_APPLY){
    V *args=copied?scratch:regs+argbase;fn=receiver;receiver=argc?args[0]:UNDEF;
    if(n==NATIVE_CALL){for(int k=1;k<argc;k++)scratch[k-1]=args[k];argc=max(0,argc-1);}
    else {V arr=argc>1?args[1]:NUL;int a=objectid(arr);argc=a?heads[a*8+5]:0;if(argc>32){fail(10,argc);return;}for(int k=0;k<argc;k++)scratch[k]=own(a,ARRAY_BASE+k);}
    copied=true;continue;
   }
   if(n>=0){V v=native(n,receiver,copied?scratch:regs+argbase,argc);regs[returnreg]=(newobj!=NUL&&!objectid(v))?newobj:v;return;}
   int fid=(t==0xfff6||t==0xfff8)?(int)(fn&65535):kind==1?code:-1;if(fid<0){fail(11,(int)fn);return;}
   if(depth>=framecap){fail(12,depth);return;}V *parent=frames+(depth-1)*8;int base=(int)parent[1]+funcs[(int)parent[2]*3+1],size=funcs[fid*3+1];if(base+size>regcap){fail(13,base+size);return;}
   for(int k=0;k<size;k++)regs[base+k]=UNDEF;for(int k=0;k<argc&&k<funcs[fid*3+2];k++)regs[base+k]=copied?scratch[k]:regs[argbase+k];
   V *frame=frames+depth*8;frame[0]=funcs[fid*3];frame[1]=base;frame[2]=fid;frame[3]=returnreg;frame[4]=fn;frame[5]=receiver;frame[6]=newobj;status[0]=depth+1;return;
  }fail(14);
 }
 __device__ void run(int budget){
  for(int tick=0;tick<budget&&status[0]>0;tick++){
   int depth=status[0],d=depth-1;V *frame=frames+d*8;int pc=(int)frame[0]++,base=frame[1];V *r=regs+base;const int *c=code+pc*8;int op=c[0],a=c[1],b=c[2],z=c[3];
   status[2]=pc;status[3]=frame[2];status[5]++;
   switch(op){
    case 0:r[a]=constants[b];break;case 1:r[a]=r[b];break;
    case 2:r[a]=get(r[b],z);break;case 3:set(a<0?tagged(0xfff9,globalid):r[a],b,r[z]);break;
    case 4:r[a]=get(r[b],key(r[z]));break;case 5:set(r[a],key(r[b]),r[z]);break;
    case 6:r[a]=binary(c[4],r[b],r[z]);break;case 7:r[a]=unary(z,r[b]);break;
    case 8:frame[0]=b;break;case 9:if(!truth(r[a]))frame[0]=b;break;case 10:if(truth(r[a]))frame[0]=b;break;
    case 11:r[a]=alloc();break;
    case 12:{V obj=alloc(2,ARRAY_PROTO);for(int i=0;i<z;i++)set(obj,ARRAY_BASE+i,r[b+i]);r[a]=obj;break;}
    case 13:{int at=status[6];if(at+c[4]>CAP_CAP){fail(20,at);break;}for(int k=0;k<c[4];k++)caps[at+k]=deref(r[z+k]);status[6]+=c[4];r[a]=tagged(0xfff6,(V)b|((V)at<<16));break;}
    case 14:invoke(r[b],r[z],base+c[4],c[5],base+a,NUL,depth);break;
    case 15:{V fn=r[b];int id=objectid(fn),kind=id?heads[id*8+1]:-1;if(kind==4){r[a]=native(heads[id*8+2],UNDEF,r+c[4],c[5]);break;}V obj=alloc(0,objectid(get(fn,KEY_PROTOTYPE)));invoke(fn,obj,base+c[4],c[5],base+a,obj,depth);break;}
    case 16:{V result=r[a],newobj=frame[6];if(newobj!=NUL&&!objectid(result))result=newobj;int target=frame[3];status[0]=depth-1;if(depth>1)regs[target]=result;break;}
    case 17:r[a]=cap(frame[4],b);break;case 18:r[a]=get(tagged(0xfff9,globalid),b);break;case 19:r[a]=frame[5];break;
    case 20:fail(15,(int)r[a]);break;
    case 21:invoke(tagged(0xfff8,(V)b|((V)(base+c[6])<<16)),r[z],base+c[4],c[5],base+a,NUL,depth);break;
    case 22:r[a]=z?cap(frame[4],b,true):tagged(0xfffe,base+b);break;
    case 23:{V ref=cap(frame[4],a,true);if(tag(ref)!=0xfffe){fail(16);break;}regs[(int)ref]=r[b];break;}
    case 24:fail(17,a);break;default:fail(18,op);break;
   }
  }
 }
 __device__ void enqueue(V value,int &tail){int id=objectid(value);if(id&&!marks[id]){marks[id]=1;queue[tail++]=id;}}
 __device__ void collect(){
  if(status[0]!=0)return;int tail=0,top=status[1];
  for(int i=0;i<top;i++)marks[i]=0;
  enqueue(tagged(0xfff9,globalid),tail);enqueue(tagged(0xfff9,rootid),tail);
  for(int at=0;at<tail;at++){
   int id=queue[at];enqueue(tagged(0xfff9,heads[id*8]),tail);
   int link=heads[id*8+6];while(link){int slot=link-1;int prop=(int)(keys[slot]&0xfffff)-1;
    if(!(heads[id*8+1]==2&&prop>=ARRAY_BASE&&prop-ARRAY_BASE>=heads[id*8+5]))enqueue(values[slot],tail);
    link=links[slot];
   }
   if(heads[id*8+1]==1)for(int c=0;c<heads[id*8+4];c++)enqueue(caps[heads[id*8+3]+c],tail);
  }
  status[7]=0;
  for(int id=1;id<top;id++)if(!marks[id]){
   int link=heads[id*8+6];while(link){int slot=link-1;link=links[slot];keys[slot]=0xffffffffffffffffULL;values[slot]=UNDEF;links[slot]=0;}
   for(int k=0;k<8;k++)heads[id*8+k]=0;heads[id*8+1]=-1;heads[id*8+7]=status[7];status[7]=id;
  }
 }
};

// Runtime dimensions are explicit to keep snapshots reproducible and permit
// memory-budget checks before creating a large batch.
#define VM_ARGS V *keys,V *values,int *heads,V *regs,V *frames,int *status,const int *code,const int *funcs,const V *constants,V *caps,int *links,int *marks,int *queue,int count,int hashcap,int objcap,int regcap,int framecap,int globalid,int rootid
#define MAKE_VM int w=blockIdx.x*blockDim.x+threadIdx.x;if(w>=count)return;VM vm;vm.keys=keys+(long long)w*hashcap;vm.values=values+(long long)w*hashcap;vm.heads=heads+(long long)w*objcap*8;vm.regs=regs+(long long)w*regcap;vm.frames=frames+(long long)w*framecap*8;vm.status=status+w*8;vm.code=code;vm.funcs=funcs;vm.constants=constants;vm.caps=caps+(long long)w*CAP_CAP;vm.links=links+(long long)w*hashcap;vm.marks=marks+(long long)w*objcap;vm.queue=queue+(long long)w*objcap;vm.hashcap=hashcap;vm.objcap=objcap;vm.regcap=regcap;vm.framecap=framecap;vm.globalid=globalid;vm.rootid=rootid;
extern "C" __global__ void clop_vm_run(VM_ARGS,int budget){MAKE_VM vm.run(budget);}
extern "C" __global__ void clop_vm_collect(VM_ARGS){MAKE_VM vm.collect();}
extern "C" __global__ void clop_vm_start(VM_ARGS,const int *actions,const int *active,int method){
 MAKE_VM if(!active[w])return;if(vm.status[0]!=0){vm.fail(19);return;}
 V root=tagged(0xfff9,rootid),fn=vm.get(root,method);int id=objectid(fn),fid=vm.heads[id*8+2];
 int size=funcs[fid*3+1];for(int i=0;i<size;i++)vm.regs[i]=UNDEF;vm.regs[0]=num(actions[w]);
 V *f=vm.frames;f[0]=funcs[fid*3];f[1]=0;f[2]=fid;f[3]=0;f[4]=fn;f[5]=root;f[6]=NUL;vm.status[0]=1;vm.status[5]=0;vm.status[6]=INITIAL_CAPS;
}
extern "C" __global__ void clop_vm_output(VM_ARGS,float *output,int outputid){
 MAKE_VM for(int i=0;i<367;i++)output[w*367+i]=(float)number(vm.own(outputid,ARRAY_BASE+i));
}
