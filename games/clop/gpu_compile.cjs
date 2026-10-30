'use strict';
// Compiler for the (deliberately small) JavaScript subset emitted by Haxe 2.10.
// The bytecode is data: CUDA executes the original solver, including its lists,
// object pools and callbacks, without a CPU physics step between GPU launches.
const fs=require('fs'),path=require('path');
const acorn=require('./assets/gpu_tools/package/dist/acorn.js');

function children(n){return Object.entries(n).flatMap(([k,v])=>k==='type'?[]:Array.isArray(v)?v.filter(x=>x&&x.type):v&&v.type?[v]:[]);}
function analyze(source){
 const ast=acorn.parse(source,{ecmaVersion:2022}),functions=[],byNode=new Map();
 function visit(n,parent=null){
  if(n.type==='FunctionExpression'||n.type==='FunctionDeclaration'||n.type==='ArrowFunctionExpression'){
   const f={id:functions.length,node:n,parent,locals:new Set(n.params.map(x=>x.name)),captures:new Set(),name:n.id?.name||'',source:source.slice(n.start,n.end)};
   if(n.id)f.locals.add(n.id.name);functions.push(f);byNode.set(n,f);
   function declarations(x){if(x!==n&&(x.type.includes('Function')))return;if(x.type==='VariableDeclarator')f.locals.add(x.id.name);if(x.type==='CatchClause')f.locals.add(x.param.name);for(const c of children(x))declarations(c);}
   declarations(n.body);parent=f;
  }
  for(const c of children(n))visit(c,parent);
 }
 visit(ast);
 function references(n,f,owner,key){
  if(n!==f.node&&byNode.has(n))return;
  if(n.type==='Identifier'){
   if((owner?.type==='MemberExpression'&&key==='property'&&!owner.computed)||
      (owner?.type==='Property'&&key==='key'&&!owner.computed)||
      (owner?.type==='VariableDeclarator'&&key==='id')||key==='params'||key==='id'||
      ((owner?.type==='BreakStatement'||owner?.type==='ContinueStatement')&&key==='label'))return;
   if(!f.locals.has(n.name)){
    let p=f.parent;while(p&&!p.locals.has(n.name))p=p.parent;
    if(p){let q=f;while(q!==p){q.captures.add(n.name);q=q.parent;}}
   }
  }
  for(const [k,v]of Object.entries(n))if(k!=='type'){
   if(Array.isArray(v)){for(const x of v)if(x?.type)references(x,f,n,k);}
   else if(v?.type)references(v,f,n,k);
  }
 }
 for(const f of functions)references(f.node,f,null,'');
 return {ast,functions,byNode};
}

function instrument(source){
 const analysis=analyze(source),edits=[];
 for(const f of analysis.functions)if(f.node.type==='FunctionExpression'||f.node.type==='ArrowFunctionExpression'){
  edits.push([f.node.start,`__gpuMark(${f.id},`,0]);
  edits.push([f.node.end,`,()=>[${[...f.captures].join(',')}])`,1]);
 }
 edits.sort((a,b)=>b[0]-a[0]||a[2]-b[2]);
 let result=source;for(const [offset,text]of edits)result=result.slice(0,offset)+text+result.slice(offset);
 const globals=[];for(const s of analysis.ast.body){if(s.type==='VariableDeclaration')for(const d of s.declarations)globals.push(d.id.name);if(s.type==='FunctionDeclaration')globals.push(s.id.name);}
 return {source:result,analysis,globals};
}

const OPS=['CONST','MOVE','GET','SET','GETKEY','SETKEY','BINARY','UNARY','JUMP','JF','JT','OBJECT','ARRAY','FUNCTION','CALL','NEW','RETURN','CAPTURE','GLOBAL','THIS','THROW','DIRECT','REF','SETCAP','UNSUPPORTED'];
const BINARY=['+','-','*','/','%','<','<=','>','>=','==','!=','===','!==','&','|','^','<<','>>','>>>','instanceof','in'];
const UNARY=['!','-','+','~','typeof','void','delete'];
class Compiler {
 constructor(analysis){this.a=analysis;this.code=[];this.strings=[];this.stringMap=new Map();this.constants=[];this.constantMap=new Map();this.meta=[];this.errors=[];}
 str(s){s=String(s);if(!this.stringMap.has(s)){this.stringMap.set(s,this.strings.length);this.strings.push(s);}return this.stringMap.get(s);}
 constant(x){let key=typeof x+':'+String(x);if(!this.constantMap.has(key)){this.constantMap.set(key,this.constants.length);this.constants.push(x===undefined?{type:'undefined'}:typeof x==='number'&&!Number.isFinite(x)?{type:'number',value:String(x)}:x);}return this.constantMap.get(key);}
 emit(op,...args){let i=this.code.length;this.code.push([OPS.indexOf(op),...args,...Array(7-args.length).fill(0)]);return i;}
 patch(i,target){this.code[i][2]=target;}
 temp(){this.peak=Math.max(this.peak,++this.next);return this.next-1;}
 load(value){const t=this.temp();this.emit('CONST',t,this.constant(value));return t;}
 variable(name){if(this.locals.has(name))return {kind:'local',id:this.locals.get(name)};let i=this.captures.indexOf(name);return i>=0?{kind:'capture',id:i}:{kind:'global',id:this.str(name)};}
 read(name){const v=this.variable(name),t=this.temp();this.emit(v.kind==='local'?'MOVE':v.kind==='capture'?'CAPTURE':'GLOBAL',t,v.id);return t;}
 assign(n,value){if(n.type==='Identifier'){const v=this.variable(n.name);if(v.kind==='local')this.emit('MOVE',v.id,value);else if(v.kind==='capture')this.emit('SETCAP',v.id,value);else this.emit('SET',-1,v.id,value);return;}
  if(n.type==='MemberExpression'){const o=this.expr(n.object);if(n.computed)this.emit('SETKEY',o,this.expr(n.property),value);else this.emit('SET',o,this.str(n.property.name),value);return;}throw Error('assignment '+n.type);}
 expressionAssignment(n){
  // Evaluate lvalue exactly once (postincremented subscripts occur in Nape).
  let read,write;if(n.left.type==='Identifier'){read=()=>this.read(n.left.name);write=v=>this.assign(n.left,v);}else if(n.left.type==='MemberExpression'){
   const o=this.expr(n.left.object),key=n.left.computed?this.expr(n.left.property):this.str(n.left.property.name),dynamic=n.left.computed;
   read=()=>{let r=this.temp();this.emit(dynamic?'GETKEY':'GET',r,o,key);return r;};write=v=>this.emit(dynamic?'SETKEY':'SET',o,key,v);
  }else throw Error('lvalue '+n.left.type);
  let val;if(n.operator==='=')val=this.expr(n.right);else {const l=read(),r=this.expr(n.right);val=this.temp();this.emit('BINARY',val,l,r,BINARY.indexOf(n.operator.slice(0,-1)));}write(val);return val;
 }
 expr(n){
  if(!n)return this.load(undefined);
  switch(n.type){
   case 'Literal':if(n.regex)throw Error('regex');if(typeof n.value==='string')this.str(n.value);return this.load(n.value);
   case 'Identifier':return this.read(n.name);
   case 'ThisExpression':{const t=this.temp();this.emit('THIS',t);return t;}
   case 'MemberExpression':{const o=this.expr(n.object),key=n.computed?this.expr(n.property):this.str(n.property.name),t=this.temp();this.emit(n.computed?'GETKEY':'GET',t,o,key);return t;}
   case 'AssignmentExpression':return this.expressionAssignment(n);
   case 'BinaryExpression':{const l=this.expr(n.left),r=this.expr(n.right),t=this.temp(),op=BINARY.indexOf(n.operator);if(op<0)throw Error('binary '+n.operator);this.emit('BINARY',t,l,r,op);return t;}
   case 'LogicalExpression':{const l=this.expr(n.left),t=this.temp();this.emit('MOVE',t,l);const j=this.emit(n.operator==='&&'?'JF':'JT',t,0);this.emit('MOVE',t,this.expr(n.right));this.patch(j,this.code.length);return t;}
   case 'ConditionalExpression':{const c=this.expr(n.test),t=this.temp(),j=this.emit('JF',c,0);this.emit('MOVE',t,this.expr(n.consequent));const end=this.emit('JUMP',0,0);this.patch(j,this.code.length);this.emit('MOVE',t,this.expr(n.alternate));this.patch(end,this.code.length);return t;}
   case 'UnaryExpression':{const r=this.expr(n.argument),t=this.temp(),op=UNARY.indexOf(n.operator);if(op<0)throw Error('unary '+n.operator);this.emit('UNARY',t,r,op);return t;}
   case 'UpdateExpression':{
    let left=n.argument,old,o,key,dyn;if(left.type==='Identifier')old=this.read(left.name);else {o=this.expr(left.object);dyn=left.computed;key=dyn?this.expr(left.property):this.str(left.property.name);old=this.temp();this.emit(dyn?'GETKEY':'GET',old,o,key);}
    const saved=this.temp();this.emit('MOVE',saved,old);const one=this.load(1),result=this.temp();this.emit('BINARY',result,saved,one,n.operator==='++'?0:1);
    if(left.type==='Identifier')this.assign(left,result);else this.emit(dyn?'SETKEY':'SET',o,key,result);return n.prefix?result:saved;
   }
   case 'SequenceExpression':{let r;for(const e of n.expressions)r=this.expr(e);return r;}
   case 'ArrayExpression':{const vals=n.elements.map(e=>this.expr(e)),base=this.next;for(const v of vals){const t=this.temp();this.emit('MOVE',t,v);}const result=this.temp();this.emit('ARRAY',result,base,vals.length);return result;}
   case 'ObjectExpression':{const t=this.temp();this.emit('OBJECT',t);for(const p of n.properties){if(p.kind!=='init'||p.computed)throw Error('object property');this.emit('SET',t,this.str(p.key.name??p.key.value),this.expr(p.value));}return t;}
   case 'FunctionExpression':case 'ArrowFunctionExpression':{
    const f=this.a.byNode.get(n),base=this.closureBases.get(n);let k=0;for(const name of f.captures){const t=base+k++,v=this.variable(name);if(v.kind==='local')this.emit('REF',t,v.id);else if(v.kind==='capture')this.emit('REF',t,v.id,1);else throw Error('capture not found '+name);}
    const t=this.temp();this.emit('FUNCTION',t,f.id,base,f.captures.size);return t;
   }
   case 'CallExpression':case 'NewExpression':{
    let receiver,fn,direct=-1;
    if(n.callee.type==='FunctionExpression'){direct=this.a.byNode.get(n.callee).id;receiver=this.load(undefined);}
    else if(n.callee.type==='MemberExpression'){receiver=this.expr(n.callee.object);fn=this.temp();this.emit(n.callee.computed?'GETKEY':'GET',fn,receiver,n.callee.computed?this.expr(n.callee.property):this.str(n.callee.property.name));}
    else {fn=this.expr(n.callee);receiver=this.load(undefined);}
    let cb=0;if(direct>=0){cb=this.next;for(const name of this.a.functions[direct].captures){const t=this.temp(),v=this.variable(name);this.emit('REF',t,v.id,v.kind==='capture'?1:0);}}
    const args=n.arguments.map(x=>this.expr(x)),base=this.next;for(const a of args){const t=this.temp();this.emit('MOVE',t,a);}const t=this.temp();
    this.emit(direct>=0?'DIRECT':n.type==='NewExpression'?'NEW':'CALL',t,direct>=0?direct:fn,receiver,base,args.length,cb);return t;
   }
   default:throw Error('expression '+n.type);
  }
 }
 stmt(n){
  if(!n)return;const saved=this.next;
  switch(n.type){
   case 'BlockStatement':for(const s of n.body)this.stmt(s);break;
   case 'EmptyStatement':break;
   case 'ExpressionStatement':this.expr(n.expression);break;
   case 'VariableDeclaration':for(const d of n.declarations)if(d.init)this.assign(d.id,this.expr(d.init));break;
   case 'ReturnStatement':this.emit('RETURN',this.expr(n.argument));break;
   case 'ThrowStatement':this.emit('THROW',this.expr(n.argument));break;
   case 'IfStatement':{const j=this.emit('JF',this.expr(n.test),0);this.stmt(n.consequent);if(n.alternate){const end=this.emit('JUMP',0,0);this.patch(j,this.code.length);this.stmt(n.alternate);this.patch(end,this.code.length);}else this.patch(j,this.code.length);break;}
   case 'WhileStatement':case 'DoWhileStatement':{
    const start=this.code.length,loop={breaks:[],continues:[]};this.loops.push(loop);let end;
    if(n.type==='WhileStatement')end=this.emit('JF',this.expr(n.test),0);
    this.stmt(n.body);const test=this.code.length;if(n.type==='DoWhileStatement')this.emit('JT',this.expr(n.test),start);else this.emit('JUMP',0,start);
    const finish=this.code.length;if(end!==undefined)this.patch(end,finish);for(const j of loop.breaks)this.patch(j,finish);for(const j of loop.continues)this.patch(j,n.type==='DoWhileStatement'?test:start);this.loops.pop();break;
   }
   case 'BreakStatement':{if(n.label)throw Error('label');this.loops.at(-1).breaks.push(this.emit('JUMP',0,0));break;}
   case 'ContinueStatement':{let l=[...this.loops].reverse().find(x=>x.continues);l.continues.push(this.emit('JUMP',0,0));break;}
   case 'SwitchStatement':{
    const val=this.expr(n.discriminant),cases=[],sw={breaks:[]};this.loops.push(sw);let def;
    for(const c of n.cases){if(c.test){const r=this.expr(c.test),eq=this.temp();this.emit('BINARY',eq,val,r,11);cases.push(this.emit('JT',eq,0));}else cases.push(null);}
    const fallback=this.emit('JUMP',0,0);for(let k=0;k<n.cases.length;k++){if(cases[k]!==null)this.patch(cases[k],this.code.length);else def=this.code.length;for(const s of n.cases[k].consequent)this.stmt(s);}
    const end=this.code.length;this.patch(fallback,def??end);for(const j of sw.breaks)this.patch(j,end);this.loops.pop();break;
   }
   case 'TryStatement':this.stmt(n.block);if(n.finalizer)this.stmt(n.finalizer);break;
   default:throw Error('statement '+n.type);
  }
  this.next=saved;
 }
 compile(){
  for(const f of this.a.functions){
   this.locals=new Map([...f.locals].map((s,i)=>[s,i]));this.captures=[...f.captures];this.next=this.locals.size;
   this.closureBases=new Map();for(const child of this.a.functions)if(child.parent===f){this.closureBases.set(child.node,this.next);this.next+=child.captures.size;}
   this.peak=this.next;this.loops=[];
   const start=this.code.length;let error=null;try{this.stmt(f.node.body);this.emit('RETURN',this.load(undefined));}catch(e){error=e.message;this.code.length=start;this.emit('UNSUPPORTED',f.id);this.errors.push({id:f.id,error,source:f.source.slice(0,80)});}
   this.meta.push({start,registers:Math.max(this.peak,1),parameters:f.node.params.length,locals:[...this.locals.keys()],captures:this.captures,error});
  }
  return {code:this.code,functions:this.meta,constants:this.constants,strings:this.strings,errors:this.errors,ops:OPS,binary:BINARY,unary:UNARY};
 }
}

module.exports={analyze,instrument,children,Compiler,OPS,BINARY,UNARY};
if(require.main===module){
 const s=fs.readFileSync(path.join(__dirname,'assets/nape_fixed.cjs'),'utf8'),a=analyze(s);
 console.log(JSON.stringify({functions:a.functions.length,captures:a.functions.filter(x=>x.captures.size).map(f=>({id:f.id,captures:[...f.captures],source:f.source.slice(0,100)}))},null,2));
}
