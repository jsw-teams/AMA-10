#include "ama10_jepa_objective.h"

#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define JEPA_VARIANCE_FLOOR 0.5f
#define JEPA_VARIANCE_EPSILON 1.0e-4f
#define JEPA_COVARIANCE_WEIGHT 0.01f

struct ama10_jepa_objective {
    ama10_ocl_ctx_t *ctx;
    ama10_cl_program_t program;
    ama10_cl_kernel_t k_loss, k_reduce_loss, k_variance_stats, k_sketch, k_sketch_mean;
    ama10_cl_kernel_t k_covariance, k_reduce_anti, k_sketch_gradient;
    ama10_cl_kernel_t k_sketch_adjoint, k_target_gradient;
    ama10_cl_mem_t d_loss_terms, d_losses, d_sketch, d_sketch_mean;
    ama10_cl_mem_t d_covariance, d_dcovariance, d_variance_terms;
    ama10_cl_mem_t d_variance_mean, d_variance_gradient;
    ama10_cl_mem_t d_covariance_terms, d_dsketch;
    size_t max_rows, width, padded_width, sketch_rank;
    size_t bytes_loss_terms, bytes_sketch, bytes_mean, bytes_variance, bytes_covariance;
    size_t last_rows;
    ama10_jepa_target_gradient_mode_t last_target_mode;
    ama10_cl_mem_t last_prediction, last_online_reg_view, last_target, last_d_prediction;
    int anti_collapse_skipped;
    int has_forward;
};

static int checked_mul_size(size_t a, size_t b, size_t *out) {
    if (!out || (b != 0 && a > SIZE_MAX / b)) return -1;
    *out = a * b;
    return 0;
}

static int set_arg(ama10_cl_kernel_t k, uint32_t i, size_t n, const void *p) {
    return ama10_ocl_set_arg(k, i, n, p);
}

static int check_mem(ama10_ocl_ctx_t *ctx, ama10_cl_mem_t mem, size_t bytes) {
    size_t actual=0; int status=0;
    if(!mem || ama10_ocl_mem_size(ctx,mem,&actual,&status)!=0 || status!=0) return -1;
    return actual>=bytes ? 0 : -2;
}

static void release_kernel(ama10_cl_kernel_t *k) {
    if(k&&*k){ama10_ocl_release_kernel(*k);*k=NULL;}
}

static void release_buffer(ama10_jepa_objective_t *o, ama10_cl_mem_t *b, size_t bytes) {
    if(o&&b&&*b)ama10_ocl_free(o->ctx,b,bytes);
}

static const char *const objective_source =
"__kernel void obj_loss(__global const float *pred,__global const float *target,\n"
" __global float *dp,__global float *terms,int N,int D,float inv){ulong x=get_global_id(0);ulong count=(ulong)N*(ulong)D;if(x>=count)return;\n"
" float e=pred[x]-target[x];dp[x]=2.0f*e*inv;terms[x]=e*e*inv;}\n"
"__kernel void obj_reduce_loss(__global const float *terms,__global float *losses,ulong count){if(get_global_id(0)!=0)return;float s=0.0f;for(ulong i=0;i<count;i++)s+=terms[i];losses[0]=s;}\n"
"__kernel void obj_variance_stats(__global const float *x,__global float *mean,__global float *dvar,__global float *terms,int N,int D){int d=(int)get_global_id(0);if(d>=D)return;float mu=0.0f;for(int n=0;n<N;n++)mu+=x[(ulong)n*D+d];mu/=(float)N;float var=0.0f;for(int n=0;n<N;n++){float z=x[(ulong)n*D+d]-mu;var=fma(z,z,var);}var/=(float)N;float root=sqrt(fmax(var+1.0e-4f,1.0e-20f));float h=0.5f-root;mean[d]=mu;if(h>0.0f){terms[d]=h*h/(float)D;dvar[d]=-h/((float)D*root);}else{terms[d]=0.0f;dvar[d]=0.0f;}}\n"
"__kernel void obj_sketch(__global const float *x,__global float *y,int N,int D,int R,int P){ulong ix=get_global_id(0),count=(ulong)N*R;if(ix>=count)return;int n=(int)(ix/(ulong)R),r=(int)(ix%(ulong)R);float s=0.0f;for(int d=0;d<D;d++){int neg=popcount((uint)(r&d))&1;s=fma(neg?-1.0f:1.0f,x[(ulong)n*D+d],s);}y[ix]=s*rsqrt((float)P);}\n"
"__kernel void obj_sketch_mean(__global const float *y,__global float *mean,int N,int R){int r=(int)get_global_id(0);if(r>=R)return;float s=0.0f;for(int n=0;n<N;n++)s+=y[(ulong)n*R+r];mean[r]=s/(float)N;}\n"
"__kernel void obj_covariance(__global const float *y,__global const float *mean,__global float *cov,__global float *dcov,\n"
" __global float *cov_terms,int N,int R){int id=(int)get_global_id(0),cnt=R*R;if(id>=cnt)return;int k=id/R,l=id%R;float c=0.0f;for(int n=0;n<N;n++){float a=y[(ulong)n*R+k]-mean[k],b=y[(ulong)n*R+l]-mean[l];c=fma(a,b,c);}c/=(float)N;cov[id]=c;cov_terms[id]=0.0f;\n"
" if(k==l)dcov[id]=0.0f;else{float denom=(float)(R*(R-1));cov_terms[id]=c*c/denom;dcov[id]=0.02f*c/denom;}}\n"
"__kernel void obj_reduce_anti(__global const float *vt,__global const float *ct,__global float *loss,int D,int R){if(get_global_id(0)!=0)return;float v=0.0f,c=0.0f;for(int i=0;i<D;i++)v+=vt[i];for(int i=0;i<R*R;i++)c+=ct[i];loss[1]=v;loss[2]=c;loss[3]=v+0.01f*c;}\n"
"__kernel void obj_sketch_gradient(__global const float *y,__global const float *mean,__global const float *dcov,__global float *dy,int N,int R){ulong ix=get_global_id(0),count=(ulong)N*R;if(ix>=count)return;int n=(int)(ix/(ulong)R),k=(int)(ix%(ulong)R);float s=0.0f;for(int l=0;l<R;l++)s=fma(dcov[k*R+l],y[(ulong)n*R+l]-mean[l],s);dy[ix]=(2.0f/(float)N)*s;}\n"
"__kernel void obj_sketch_adjoint(__global const float *dy,__global const float *x,__global const float *mean,__global const float *dvar,__global float *dx,int N,int D,int R,int P){ulong ix=get_global_id(0),count=(ulong)N*D;if(ix>=count)return;int n=(int)(ix/(ulong)D),d=(int)(ix%(ulong)D);float s=0.0f;for(int r=0;r<R;r++){int neg=popcount((uint)(r&d))&1;s=fma(neg?-1.0f:1.0f,dy[(ulong)n*R+r],s);}float dv=(2.0f/(float)N)*dvar[d]*(x[ix]-mean[d]);dx[ix]=s*rsqrt((float)P)+dv;}\n"
"__kernel void obj_target_gradient(__global const float *dp,__global float *dt,ulong count,int mode){ulong i=get_global_id(0);if(i>=count)return;dt[i]=(mode==1)?-dp[i]:0.0f;}\n";

int ama10_jepa_objective_init(ama10_jepa_objective_t **out, ama10_ocl_ctx_t *ctx,
                              size_t max_rows, size_t width) {
    if(!out)return -1;
    *out=NULL;
    if(!ctx||!ctx->initialized||!max_rows||max_rows>(size_t)INT_MAX||width<2||width>AMA10_JEPA_MAX_WIDTH)return -2;
    size_t padded=1;
    while(padded<width)padded<<=1;
    size_t rank=padded<64?padded:64,nw,nr,rr;
    if(padded>AMA10_JEPA_MAX_WIDTH||checked_mul_size(max_rows,width,&nw)!=0||
       checked_mul_size(max_rows,rank,&nr)!=0||checked_mul_size(rank,rank,&rr)!=0||
       nw>SIZE_MAX/sizeof(float)||nr>SIZE_MAX/sizeof(float)||rr>SIZE_MAX/sizeof(float))return -3;
    ama10_jepa_objective_t *o=(ama10_jepa_objective_t*)calloc(1,sizeof(*o));
    if(!o)return -4;
    o->ctx=ctx;o->max_rows=max_rows;o->width=width;o->padded_width=padded;o->sketch_rank=rank;
    o->bytes_loss_terms=nw*sizeof(float);o->bytes_sketch=nr*sizeof(float);
    o->bytes_mean=rank*sizeof(float);o->bytes_variance=width*sizeof(float);o->bytes_covariance=rr*sizeof(float);
    int rc=-5;
    if(ama10_ocl_build_program_quiet(ctx,objective_source,NULL,&o->program)!=0)goto fail;
#define CREATE(field,name) do{if(ama10_ocl_create_kernel(o->program,name,&o->field)!=0)goto fail;}while(0)
    CREATE(k_loss,"obj_loss");CREATE(k_reduce_loss,"obj_reduce_loss");
    CREATE(k_variance_stats,"obj_variance_stats");
    CREATE(k_sketch,"obj_sketch");CREATE(k_sketch_mean,"obj_sketch_mean");
    CREATE(k_covariance,"obj_covariance");CREATE(k_reduce_anti,"obj_reduce_anti");
    CREATE(k_sketch_gradient,"obj_sketch_gradient");CREATE(k_sketch_adjoint,"obj_sketch_adjoint");
    CREATE(k_target_gradient,"obj_target_gradient");
#undef CREATE
    o->d_loss_terms=ama10_ocl_alloc(ctx,o->bytes_loss_terms);
    o->d_losses=ama10_ocl_alloc(ctx,4*sizeof(float));
    o->d_sketch=ama10_ocl_alloc(ctx,o->bytes_sketch);
    o->d_sketch_mean=ama10_ocl_alloc(ctx,o->bytes_mean);
    o->d_covariance=ama10_ocl_alloc(ctx,o->bytes_covariance);
    o->d_dcovariance=ama10_ocl_alloc(ctx,o->bytes_covariance);
    o->d_variance_terms=ama10_ocl_alloc(ctx,o->bytes_variance);
    o->d_variance_mean=ama10_ocl_alloc(ctx,o->bytes_variance);
    o->d_variance_gradient=ama10_ocl_alloc(ctx,o->bytes_variance);
    o->d_covariance_terms=ama10_ocl_alloc(ctx,o->bytes_covariance);
    o->d_dsketch=ama10_ocl_alloc(ctx,o->bytes_sketch);
    if(!o->d_loss_terms||!o->d_losses||!o->d_sketch||!o->d_sketch_mean||
       !o->d_covariance||!o->d_dcovariance||!o->d_variance_terms||
       !o->d_variance_mean||!o->d_variance_gradient||
       !o->d_covariance_terms||!o->d_dsketch)goto fail;
    *out=o;return 0;
fail:
    ama10_jepa_objective_destroy(&o);
    return rc;
}

void ama10_jepa_objective_destroy(ama10_jepa_objective_t **op) {
    if(!op||!*op)return;
    ama10_jepa_objective_t *o=*op;
    release_kernel(&o->k_loss);release_kernel(&o->k_reduce_loss);
    release_kernel(&o->k_variance_stats);
    release_kernel(&o->k_sketch);release_kernel(&o->k_sketch_mean);
    release_kernel(&o->k_covariance);release_kernel(&o->k_reduce_anti);
    release_kernel(&o->k_sketch_gradient);release_kernel(&o->k_sketch_adjoint);
    release_kernel(&o->k_target_gradient);
    if(o->program)ama10_ocl_release_program(o->program);
    release_buffer(o,&o->d_loss_terms,o->bytes_loss_terms);
    release_buffer(o,&o->d_losses,4*sizeof(float));
    release_buffer(o,&o->d_sketch,o->bytes_sketch);
    release_buffer(o,&o->d_sketch_mean,o->bytes_mean);
    release_buffer(o,&o->d_covariance,o->bytes_covariance);
    release_buffer(o,&o->d_dcovariance,o->bytes_covariance);
    release_buffer(o,&o->d_variance_terms,o->bytes_variance);
    release_buffer(o,&o->d_variance_mean,o->bytes_variance);
    release_buffer(o,&o->d_variance_gradient,o->bytes_variance);
    release_buffer(o,&o->d_covariance_terms,o->bytes_covariance);
    release_buffer(o,&o->d_dsketch,o->bytes_sketch);
    free(o);*op=NULL;
}

#define SET(k,i,x) do{if(set_arg((k),(i),sizeof(x),&(x))!=0)return -20;}while(0)

int ama10_jepa_objective_forward(ama10_jepa_objective_t *o,size_t rows,
                                 ama10_jepa_target_gradient_mode_t mode,
                                 ama10_cl_mem_t prediction,ama10_cl_mem_t online,
                                 ama10_cl_mem_t target,ama10_cl_mem_t d_prediction,
                                 ama10_jepa_objective_result_t *result) {
    if(o)o->has_forward=0;
    if(!o||!result||rows==0||rows>o->max_rows||rows>(size_t)INT_MAX||
       (mode!=AMA10_JEPA_TARGET_GRADIENT_DETACHED&&mode!=AMA10_JEPA_TARGET_GRADIENT_SYMMETRIC)||
       !prediction||!online||!target||!d_prediction)return -1;
    size_t count;
    if(checked_mul_size(rows,o->width,&count)!=0)return -2;
    size_t tensor_bytes=count*sizeof(float);
    if(check_mem(o->ctx,prediction,tensor_bytes)!=0||check_mem(o->ctx,online,tensor_bytes)!=0||
       check_mem(o->ctx,target,tensor_bytes)!=0||check_mem(o->ctx,d_prediction,tensor_bytes)!=0)return -3;
    if(prediction==d_prediction||online==d_prediction||target==d_prediction)return -4;
    int n=(int)rows,d=(int)o->width,r=(int)o->sketch_rank,p=(int)o->padded_width;
    float inv=1.0f/(float)count;
    ama10_cl_kernel_t k=o->k_loss;
    SET(k,0,prediction);SET(k,1,target);SET(k,2,d_prediction);SET(k,3,o->d_loss_terms);
    SET(k,4,n);SET(k,5,d);SET(k,6,inv);
    if(ama10_ocl_launch_1d(o->ctx,k,count,64)!=0)return -5;
    k=o->k_reduce_loss;
    SET(k,0,o->d_loss_terms);SET(k,1,o->d_losses);SET(k,2,count);
    if(ama10_ocl_launch_1d(o->ctx,k,1,1)!=0)return -6;
    memset(result,0,sizeof(*result));
    float losses[4]={0,0,0,0};
    if(ama10_ocl_d2h(o->ctx,&losses[0],o->d_losses,0,sizeof(float))!=0)return -7;
    o->anti_collapse_skipped=rows<2;
    if(rows>=2) {
        k=o->k_variance_stats;
        SET(k,0,online);SET(k,1,o->d_variance_mean);SET(k,2,o->d_variance_gradient);
        SET(k,3,o->d_variance_terms);SET(k,4,n);SET(k,5,d);
        if(ama10_ocl_launch_1d(o->ctx,k,o->width,64)!=0)return -8;
        k=o->k_sketch;
        SET(k,0,online);SET(k,1,o->d_sketch);SET(k,2,n);SET(k,3,d);SET(k,4,r);SET(k,5,p);
        if(ama10_ocl_launch_1d(o->ctx, k, rows*o->sketch_rank,64)!=0)return -9;
        k=o->k_sketch_mean;
        SET(k,0,o->d_sketch);SET(k,1,o->d_sketch_mean);SET(k,2,n);SET(k,3,r);
        if(ama10_ocl_launch_1d(o->ctx,k,o->sketch_rank,64)!=0)return -10;
        size_t covariance_count=o->sketch_rank*o->sketch_rank;
        k=o->k_covariance;
        SET(k,0,o->d_sketch);SET(k,1,o->d_sketch_mean);SET(k,2,o->d_covariance);
        SET(k,3,o->d_dcovariance);SET(k,4,o->d_covariance_terms);
        SET(k,5,n);SET(k,6,r);
        if(ama10_ocl_launch_1d(o->ctx,k,covariance_count,64)!=0)return -11;
        k=o->k_reduce_anti;
        SET(k,0,o->d_variance_terms);SET(k,1,o->d_covariance_terms);SET(k,2,o->d_losses);SET(k,3,d);SET(k,4,r);
        if(ama10_ocl_launch_1d(o->ctx,k,1,1)!=0)return -12;
        if(ama10_ocl_d2h(o->ctx,&losses[1],o->d_losses,sizeof(float),3*sizeof(float))!=0)return -13;
    } else losses[1]=losses[2]=losses[3]=0.0f;
    result->rows=rows;result->width=o->width;result->padded_width=o->padded_width;
    result->sketch_rank=o->sketch_rank;result->prediction_loss=losses[0];
    result->variance_loss=losses[1];result->covariance_loss=losses[2];
    result->anti_collapse_loss=losses[3];result->anti_collapse_skipped=o->anti_collapse_skipped;
    o->last_rows=rows;o->last_target_mode=mode;o->last_prediction=prediction;
    o->last_online_reg_view=online;o->last_target=target;o->last_d_prediction=d_prediction;
    o->has_forward=1;
    return 0;
}

int ama10_jepa_objective_backward(ama10_jepa_objective_t *o,ama10_cl_mem_t d_target,
                                  ama10_cl_mem_t d_online) {
    if(!o||!o->has_forward||!d_target||!d_online||d_target==d_online||
       d_target==o->last_d_prediction||d_online==o->last_d_prediction)return -1;
    size_t count=o->last_rows*o->width,bytes=count*sizeof(float);
    if(check_mem(o->ctx,d_target,bytes)!=0||check_mem(o->ctx,d_online,bytes)!=0)return -2;
    if(d_target==o->last_prediction||d_target==o->last_target||d_target==o->last_online_reg_view||
       d_online==o->last_prediction||d_online==o->last_target||d_online==o->last_online_reg_view)return -3;
    int mode=(int)o->last_target_mode,n=(int)o->last_rows,d=(int)o->width;
    ama10_cl_kernel_t k=o->k_target_gradient;
    SET(k,0,o->last_d_prediction);SET(k,1,d_target);SET(k,2,count);SET(k,3,mode);
    if(ama10_ocl_launch_1d(o->ctx,k,count,64)!=0)return -4;
    if(o->anti_collapse_skipped) {
        if(ama10_ocl_zero(o->ctx,d_online,0,bytes)!=0)return -5;
    } else {
        int r=(int)o->sketch_rank,p=(int)o->padded_width;
        k=o->k_sketch_gradient;
        SET(k,0,o->d_sketch);SET(k,1,o->d_sketch_mean);SET(k,2,o->d_dcovariance);
        SET(k,3,o->d_dsketch);SET(k,4,n);SET(k,5,r);
        if(ama10_ocl_launch_1d(o->ctx,k,o->last_rows*o->sketch_rank,64)!=0)return -6;
        k=o->k_sketch_adjoint;
        SET(k,0,o->d_dsketch);SET(k,1,o->last_online_reg_view);
        SET(k,2,o->d_variance_mean);SET(k,3,o->d_variance_gradient);
        SET(k,4,d_online);SET(k,5,n);SET(k,6,d);SET(k,7,r);SET(k,8,p);
        if(ama10_ocl_launch_1d(o->ctx,k,count,64)!=0)return -7;
    }
    o->has_forward=0;o->last_rows=0;
    o->last_prediction=NULL;o->last_online_reg_view=NULL;o->last_target=NULL;o->last_d_prediction=NULL;
    return 0;
}

#undef SET

static unsigned popcount_u32(uint32_t x) {
    unsigned n=0;while(x){x&=x-1u;n++;}return n;
}

static int cpu_args(size_t rows,size_t width,ama10_jepa_target_gradient_mode_t mode,
                    const float *prediction,const float *online,const float *target,
                    float *dp,float *dt,float *donline,ama10_jepa_objective_result_t *result) {
    return rows>0&&width>=2&&width<=AMA10_JEPA_MAX_WIDTH&&
       (mode==AMA10_JEPA_TARGET_GRADIENT_DETACHED||mode==AMA10_JEPA_TARGET_GRADIENT_SYMMETRIC)&&
       prediction&&online&&target&&dp&&dt&&donline&&result;
}

int ama10_jepa_objective_cpu_reference(size_t rows,size_t width,
                                       ama10_jepa_target_gradient_mode_t mode,
                                       const float *prediction,const float *online,
                                       const float *target,float *dp,float *dt,float *donline,
                                       ama10_jepa_objective_result_t *result) {
    if(!cpu_args(rows,width,mode,prediction,online,target,dp,dt,donline,result))return -1;
    size_t padded=1;while(padded<width)padded<<=1;
    size_t rank=padded<64?padded:64,count;
    if(checked_mul_size(rows,width,&count)!=0)return -2;
    size_t nr,rr;
    if(checked_mul_size(rows,rank,&nr)!=0||checked_mul_size(rank,rank,&rr)!=0)return -3;
    float *y=(float*)calloc(nr,sizeof(float)),*sketch_mean=(float*)calloc(rank,sizeof(float));
    float *dcov=(float*)calloc(rr,sizeof(float)),*dy=(float*)calloc(nr,sizeof(float));
    float *var_terms=(float*)calloc(width,sizeof(float)),*var_mean=(float*)calloc(width,sizeof(float));
    float *dvar=(float*)calloc(width,sizeof(float)),*cov_terms=(float*)calloc(rr,sizeof(float));
    if(!y||!sketch_mean||!dcov||!dy||!var_terms||!var_mean||!dvar||!cov_terms) {
        free(y);free(sketch_mean);free(dcov);free(dy);free(var_terms);free(var_mean);free(dvar);free(cov_terms);return -4;
    }
    memset(result,0,sizeof(*result));
    double pred_loss=0.0;
    float inv=1.0f/(float)count;
    for(size_t i=0;i<count;i++) {
        float e=prediction[i]-target[i];
        pred_loss+=(double)e*(double)e;
        dp[i]=2.0f*e*inv;
        dt[i]=(mode==AMA10_JEPA_TARGET_GRADIENT_SYMMETRIC)?-dp[i]:0.0f;
        donline[i]=0.0f;
    }
    result->rows=rows;result->width=width;result->padded_width=padded;
    result->sketch_rank=rank;result->prediction_loss=(float)(pred_loss/(double)count);
    result->anti_collapse_skipped=rows<2;
    if(rows>=2) {
        float scale=1.0f/sqrtf((float)padded);
        double lv=0.0,lc=0.0;
        float denom=(float)(rank*(rank-1));
        /* Full-coordinate variance term covers every latent channel. */
        for(size_t d=0;d<width;d++) {
            float mu=0.0f,var=0.0f;
            for(size_t n=0;n<rows;n++)mu+=online[n*width+d];
            mu/=(float)rows;
            for(size_t n=0;n<rows;n++) { float z=online[n*width+d]-mu; var+=z*z; }
            var/=(float)rows;
            float root=sqrtf(var+JEPA_VARIANCE_EPSILON);
            float hinge=JEPA_VARIANCE_FLOOR-root;
            var_mean[d]=mu;
            if(hinge>0.0f) {
                var_terms[d]=hinge*hinge/(float)width;
                dvar[d]=-hinge/((float)width*root);
                lv+=var_terms[d];
            }
        }
        /* A compact Walsh view supplies the covariance penalty; the variance
           guarantee above is computed directly in all original coordinates. */
        for(size_t n=0;n<rows;n++)for(size_t r=0;r<rank;r++) {
            float sum=0.0f;
            for(size_t d=0;d<width;d++) {
                float sign=(popcount_u32((uint32_t)(r&d))&1u)?-1.0f:1.0f;
                sum+=sign*online[n*width+d];
            }
            y[n*rank+r]=sum*scale;
            sketch_mean[r]+=y[n*rank+r]/(float)rows;
        }
        for(size_t k=0;k<rank;k++)for(size_t l=0;l<rank;l++) {
            double sum=0.0;
            for(size_t n=0;n<rows;n++)sum+=(double)(y[n*rank+k]-sketch_mean[k])*(double)(y[n*rank+l]-sketch_mean[l]);
            float c=(float)(sum/(double)rows);
            if(k!=l) {
                cov_terms[k*rank+l]=c*c/denom;
                dcov[k*rank+l]=0.02f*c/denom;
            }
        }
        for(size_t i=0;i<rr;i++)lc+=cov_terms[i];
        for(size_t n=0;n<rows;n++)for(size_t k=0;k<rank;k++) {
            float sum=0.0f;
            for(size_t l=0;l<rank;l++)sum+=dcov[k*rank+l]*(y[n*rank+l]-sketch_mean[l]);
            dy[n*rank+k]=2.0f*sum/(float)rows;
        }
        for(size_t n=0;n<rows;n++)for(size_t d=0;d<width;d++) {
            float sum=0.0f;
            for(size_t r=0;r<rank;r++) {
                float sign=(popcount_u32((uint32_t)(r&d))&1u)?-1.0f:1.0f;
                sum+=sign*dy[n*rank+r];
            }
            donline[n*width+d]=sum*scale+
                (2.0f/(float)rows)*dvar[d]*(online[n*width+d]-var_mean[d]);
        }
        result->variance_loss=(float)lv;result->covariance_loss=(float)lc;
        result->anti_collapse_loss=result->variance_loss+JEPA_COVARIANCE_WEIGHT*result->covariance_loss;
    }
    free(y);free(sketch_mean);free(dcov);free(dy);free(var_terms);free(var_mean);free(dvar);free(cov_terms);
    return 0;
}

static double normalized_error(double a,double b) {
    return fabs(a-b)/(1.0+fabs(b));
}

static double cpu_total_loss(const float *pred,const float *online,const float *target,
                             size_t rows,size_t width) {
    size_t count=rows*width;
    float *dp=(float*)malloc(count*sizeof(float)),*dt=(float*)malloc(count*sizeof(float));
    float *dr=(float*)malloc(count*sizeof(float));
    ama10_jepa_objective_result_t r;double z=INFINITY;
    if(dp&&dt&&dr&&ama10_jepa_objective_cpu_reference(rows,width,AMA10_JEPA_TARGET_GRADIENT_DETACHED,
        pred,online,target,dp,dt,dr,&r)==0)z=(double)r.prediction_loss+(double)r.anti_collapse_loss;
    free(dp);free(dt);free(dr);return z;
}

int ama10_jepa_objective_self_test(ama10_ocl_ctx_t *ctx,
                                   ama10_jepa_objective_test_metrics_t *metrics) {
    enum { N=4,D=128 };
    ama10_jepa_objective_t *o=NULL;
    ama10_cl_mem_t dpred=NULL,donline=NULL,dtarget=NULL,ddp=NULL,ddt=NULL,ddonline=NULL;
    float pred[N*D],online[N*D],target[N*D],gdp[N*D],gdt[N*D],gdo[N*D];
    float rdp[N*D],rdt[N*D],rdo[N*D];
    ama10_jepa_objective_result_t result,ref;
    double max_fwd=0.0,max_grad=0.0,max_fd=0.0;
    const char *stage="allocation";
    int rc=-1;
    if(metrics){metrics->max_forward_normalized_error=INFINITY;metrics->max_gradient_normalized_error=INFINITY;metrics->max_sampled_centered_fd_normalized_error=INFINITY;}
    if(!ctx||!ctx->initialized)return -1;
    for(size_t i=0;i<N*D;i++) {
        pred[i]=0.23f*sinf((float)(i+1)*0.37f);
        target[i]=0.17f*cosf((float)(i+3)*0.29f);
        online[i]=0.9f*sinf((float)(i+2)*0.61f)+0.15f*cosf((float)(i+1)*0.13f);
    }
    if(ama10_jepa_objective_init(&o,ctx,N,D)!=0)return -2;
    dpred=ama10_ocl_alloc(ctx,sizeof(pred));donline=ama10_ocl_alloc(ctx,sizeof(online));
    dtarget=ama10_ocl_alloc(ctx,sizeof(target));ddp=ama10_ocl_alloc(ctx,sizeof(pred));
    ddt=ama10_ocl_alloc(ctx,sizeof(target));ddonline=ama10_ocl_alloc(ctx,sizeof(online));
    if(!dpred||!donline||!dtarget||!ddp||!ddt||!ddonline)goto cleanup;
    if(ama10_ocl_h2d(ctx,dpred,0,pred,sizeof(pred))!=0||
       ama10_ocl_h2d(ctx,donline,0,online,sizeof(online))!=0||
       ama10_ocl_h2d(ctx,dtarget,0,target,sizeof(target))!=0)goto cleanup;
    for(int mode=AMA10_JEPA_TARGET_GRADIENT_DETACHED;mode<=AMA10_JEPA_TARGET_GRADIENT_SYMMETRIC;mode++) {
        stage=(mode==AMA10_JEPA_TARGET_GRADIENT_DETACHED)?"detached parity":"symmetric parity";
        if(ama10_jepa_objective_cpu_reference(N,D,(ama10_jepa_target_gradient_mode_t)mode,
            pred,online,target,rdp,rdt,rdo,&ref)!=0||
           ama10_jepa_objective_forward(o,N,(ama10_jepa_target_gradient_mode_t)mode,
            dpred,donline,dtarget,ddp,&result)!=0||
           ama10_jepa_objective_backward(o,ddt,ddonline)!=0)goto cleanup;
        if(ama10_ocl_d2h(ctx,gdp,ddp,0,sizeof(gdp))!=0||
           ama10_ocl_d2h(ctx,gdt,ddt,0,sizeof(gdt))!=0||
           ama10_ocl_d2h(ctx,gdo,ddonline,0,sizeof(gdo))!=0)goto cleanup;
        for(size_t i=0;i<N*D;i++) {
            double ef=normalized_error(gdp[i],rdp[i]);if(ef>max_fwd)max_fwd=ef;
            double e1=normalized_error(gdt[i],rdt[i]),e2=normalized_error(gdo[i],rdo[i]);
            if(e1>max_grad)max_grad=e1;
            if(e2>max_grad)max_grad=e2;
            if(mode==AMA10_JEPA_TARGET_GRADIENT_DETACHED&&gdt[i]!=0.0f)goto cleanup;
            if(mode==AMA10_JEPA_TARGET_GRADIENT_SYMMETRIC&&gdt[i]!=-gdp[i])goto cleanup;
        }
        {
            double ep=normalized_error(result.prediction_loss,ref.prediction_loss);
            double ev=normalized_error(result.variance_loss,ref.variance_loss);
            double ec=normalized_error(result.covariance_loss,ref.covariance_loss);
            double ea=normalized_error(result.anti_collapse_loss,ref.anti_collapse_loss);
            if(ep>max_fwd)max_fwd=ep;
            if(ev>max_fwd)max_fwd=ev;
            if(ec>max_fwd)max_fwd=ec;
            if(ea>max_fwd)max_fwd=ea;
            if(ep>2e-5||ev>2e-5||ec>2e-5||ea>2e-5||result.anti_collapse_skipped) {
                fprintf(stderr,"[JEPA-OBJECTIVE-SELF-TEST-DIAG] mode=%d gpu_loss=(%.9g,%.9g,%.9g,%.9g) cpu_loss=(%.9g,%.9g,%.9g,%.9g) err=(%.3e,%.3e,%.3e,%.3e) skip=%d\n",
                    mode,result.prediction_loss,result.variance_loss,result.covariance_loss,result.anti_collapse_loss,
                    ref.prediction_loss,ref.variance_loss,ref.covariance_loss,ref.anti_collapse_loss,
                    ep,ev,ec,ea,result.anti_collapse_skipped);
                goto cleanup;
            }
        }
    }
    stage="parity threshold";
    if(max_fwd>2.0e-5||max_grad>2.0e-5)goto cleanup;
    /* One centered finite difference in each external branch at a noncollapsed point. */
    stage="finite difference setup";
    if(ama10_jepa_objective_cpu_reference(N,D,AMA10_JEPA_TARGET_GRADIENT_SYMMETRIC,
        pred,online,target,rdp,rdt,rdo,&ref)!=0)goto cleanup;
    size_t ip=0,it=0,io=0;
    for(size_t i=1;i<N*D;i++){if(fabsf(rdp[i])>fabsf(rdp[ip]))ip=i;if(fabsf(rdt[i])>fabsf(rdt[it]))it=i;if(fabsf(rdo[i])>fabsf(rdo[io]))io=i;}
    {
        stage="centered finite difference";
        const float eps=1.0e-3f;
        float original=pred[ip];pred[ip]=original+eps;double plus=cpu_total_loss(pred,online,target,N,D);
        pred[ip]=original-eps;double minus=cpu_total_loss(pred,online,target,N,D);pred[ip]=original;
        double fd=(plus-minus)/(2.0*eps);double er=normalized_error(fd,rdp[ip]);if(er>max_fd)max_fd=er;
        original=target[it];target[it]=original+eps;plus=cpu_total_loss(pred,online,target,N,D);
        target[it]=original-eps;minus=cpu_total_loss(pred,online,target,N,D);target[it]=original;
        fd=(plus-minus)/(2.0*eps);er=normalized_error(fd,rdt[it]);if(er>max_fd)max_fd=er;
        original=online[io];online[io]=original+eps;plus=cpu_total_loss(pred,online,target,N,D);
        online[io]=original-eps;minus=cpu_total_loss(pred,online,target,N,D);online[io]=original;
        fd=(plus-minus)/(2.0*eps);er=normalized_error(fd,rdo[io]);if(er>max_fd)max_fd=er;
    }
    stage="finite difference threshold";
    if(max_fd>2.0e-2)goto cleanup;
    /* The historical 64-row sketch annihilates e0-e64 at D=128. Full-coordinate
       variance must still detect and push apart this low-variance direction. */
    {
        float geometry_online[N*D]={0}, geometry_pred[N*D]={0}, geometry_target[N*D]={0};
        float geometry_grad[2*D];
        geometry_online[0*D+0]=0.1f; geometry_online[0*D+64]=-0.1f;
        geometry_online[1*D+0]=-0.1f; geometry_online[1*D+64]=0.1f;
        if(ama10_ocl_h2d(ctx,dpred,0,geometry_pred,2u*D*sizeof(float))!=0||
           ama10_ocl_h2d(ctx,donline,0,geometry_online,2u*D*sizeof(float))!=0||
           ama10_ocl_h2d(ctx,dtarget,0,geometry_target,2u*D*sizeof(float))!=0||
           ama10_jepa_objective_cpu_reference(2,D,AMA10_JEPA_TARGET_GRADIENT_DETACHED,
                geometry_pred,geometry_online,geometry_target,rdp,rdt,rdo,&ref)!=0||
           ama10_jepa_objective_forward(o,2,AMA10_JEPA_TARGET_GRADIENT_DETACHED,
                dpred,donline,dtarget,ddp,&result)!=0||
           ama10_jepa_objective_backward(o,ddt,ddonline)!=0||
           ama10_ocl_d2h(ctx,geometry_grad,ddonline,0,sizeof(geometry_grad))!=0) goto cleanup;
        if(!(result.variance_loss>0.0f)||result.covariance_loss!=0.0f||
           fabsf(result.variance_loss-ref.variance_loss)>2.0e-6f||
           fabsf(geometry_grad[0])<=1.0e-6f||fabsf(geometry_grad[64])<=1.0e-6f||
           fabsf(geometry_grad[D])<=1.0e-6f||fabsf(geometry_grad[D+64])<=1.0e-6f) goto cleanup;
    }
    /* N=1 keeps prediction loss but skips anti-collapse and overwrites its gradient with zero. */
    stage="N=1 detached";
    if(ama10_jepa_objective_forward(o,1,AMA10_JEPA_TARGET_GRADIENT_DETACHED,
        dpred,donline,dtarget,ddp,&result)!=0||!result.anti_collapse_skipped||
       result.variance_loss!=0.0f||result.covariance_loss!=0.0f||result.anti_collapse_loss!=0.0f||
       ama10_jepa_objective_backward(o,ddt,ddonline)!=0||
       ama10_ocl_d2h(ctx,gdo,ddonline,0,D*sizeof(float))!=0)goto cleanup;
    for(size_t i=0;i<D;i++)if(gdo[i]!=0.0f)goto cleanup;
    stage="N=1 symmetric";
    if(ama10_jepa_objective_forward(o,1,AMA10_JEPA_TARGET_GRADIENT_SYMMETRIC,
        dpred,donline,dtarget,ddp,&result)!=0||!result.anti_collapse_skipped||
       ama10_jepa_objective_backward(o,ddt,ddonline)!=0||
       ama10_ocl_d2h(ctx,gdp,ddp,0,D*sizeof(float))!=0||
       ama10_ocl_d2h(ctx,gdt,ddt,0,D*sizeof(float))!=0)goto cleanup;
    for(size_t i=0;i<D;i++)if(gdt[i]!=-gdp[i])goto cleanup;
    if(metrics){metrics->max_forward_normalized_error=max_fwd;metrics->max_gradient_normalized_error=max_grad;metrics->max_sampled_centered_fd_normalized_error=max_fd;}
    rc=0;
cleanup:
    if(rc!=0)fprintf(stderr,"[JEPA-OBJECTIVE-SELF-TEST] failed stage=%s parity=%.3e gradient=%.3e fd=%.3e\n",stage,max_fwd,max_grad,max_fd);
    if(dpred)ama10_ocl_free(ctx,&dpred,sizeof(pred));
    if(donline)ama10_ocl_free(ctx,&donline,sizeof(online));
    if(dtarget)ama10_ocl_free(ctx,&dtarget,sizeof(target));
    if(ddp)ama10_ocl_free(ctx,&ddp,sizeof(pred));
    if(ddt)ama10_ocl_free(ctx,&ddt,sizeof(target));
    if(ddonline)ama10_ocl_free(ctx,&ddonline,sizeof(online));
    ama10_jepa_objective_destroy(&o);
    return rc;
}
