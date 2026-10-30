// Length-prefixed binary pipe, identical framing to direct_worker.cjs.
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <vector>

static std::vector<unsigned char> input, output;

static bool read_exact(void *data, size_t size){
 unsigned char *p=(unsigned char*)data;
 while(size){size_t n=fread(p,1,size,stdin);if(!n)return false;p+=n;size-=n;}
 return true;
}
int clop_in_packet(){
 uint32_t size;
 if(!read_exact(&size,4))return -1;
 input.resize(size);
 if(size&&!read_exact(input.data(),size))return -1;
 return (int)size;
}
// Out-of-range reads return 0; ClopNative validates packet sizes first.
int clop_in_u32(int offset){if(offset<0||(size_t)offset+4>input.size())return 0;uint32_t x;memcpy(&x,input.data()+offset,4);return (int)x;}
int clop_in_u8(int offset){if(offset<0||(size_t)offset>=input.size())return 0;return input[offset];}
void clop_out_begin(){output.clear();}
void clop_out_u32(int x){uint32_t v=(uint32_t)x;unsigned char b[4];memcpy(b,&v,4);output.insert(output.end(),b,b+4);}
void clop_out_u8(int x){output.push_back((unsigned char)x);}
void clop_out_f32(double x){float v=(float)x;unsigned char b[4];memcpy(b,&v,4);output.insert(output.end(),b,b+4);}
void clop_out_send(){
 uint32_t size=(uint32_t)output.size();
 fwrite(&size,4,1,stdout);if(size)fwrite(output.data(),1,size,stdout);fflush(stdout);
}
void clop_out_error(const char *message){
 output.clear();
 uint32_t head[2]={0xffffffffu,(uint32_t)strlen(message)};
 fwrite(head,4,2,stdout);fwrite(message,1,head[1],stdout);fflush(stdout);
}
