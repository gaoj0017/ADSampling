#pragma once
#include "hnswlib.h"

namespace hnswlib {

    static float
    L2Sqr(const void *pVect1v, const void *pVect2v, const void *qty_ptr) {
        const float *pVect1 = (const float *) pVect1v;
        const float *pVect2 = (const float *) pVect2v;
        size_t qty = *((const size_t *) qty_ptr);

        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        size_t i = 0;
        for (; i + 4 <= qty; i += 4) {
            float t0 = pVect1[i]     - pVect2[i];
            float t1 = pVect1[i + 1] - pVect2[i + 1];
            float t2 = pVect1[i + 2] - pVect2[i + 2];
            float t3 = pVect1[i + 3] - pVect2[i + 3];
            s0 += t0 * t0;
            s1 += t1 * t1;
            s2 += t2 * t2;
            s3 += t3 * t3;
        }
        float res = (s0 + s1) + (s2 + s3);
        for (; i < qty; i++) {
            float t = pVect1[i] - pVect2[i];
            res += t * t;
        }
        return (res);
    }

#if defined(USE_AVX512)

    // Favor using AVX512 if available.
    static float
    L2SqrSIMD16ExtAVX512(const void *pVect1v, const void *pVect2v, const void *qty_ptr) {
        const float *pVect1 = (const float *) pVect1v;
        const float *pVect2 = (const float *) pVect2v;
        size_t qty = *((const size_t *) qty_ptr);
        size_t qty16 = qty >> 4;
        const float *pEnd1 = pVect1 + (qty16 << 4);
        const float *pEnd64 = pVect1 + ((qty >> 6) << 6);

        __m512 sum0 = _mm512_setzero_ps();
        __m512 sum1 = _mm512_setzero_ps();
        __m512 sum2 = _mm512_setzero_ps();
        __m512 sum3 = _mm512_setzero_ps();

        while (pVect1 < pEnd64) {
            __m512 d0 = _mm512_sub_ps(_mm512_loadu_ps(pVect1),      _mm512_loadu_ps(pVect2));
            __m512 d1 = _mm512_sub_ps(_mm512_loadu_ps(pVect1 + 16), _mm512_loadu_ps(pVect2 + 16));
            __m512 d2 = _mm512_sub_ps(_mm512_loadu_ps(pVect1 + 32), _mm512_loadu_ps(pVect2 + 32));
            __m512 d3 = _mm512_sub_ps(_mm512_loadu_ps(pVect1 + 48), _mm512_loadu_ps(pVect2 + 48));
            sum0 = _mm512_fmadd_ps(d0, d0, sum0);
            sum1 = _mm512_fmadd_ps(d1, d1, sum1);
            sum2 = _mm512_fmadd_ps(d2, d2, sum2);
            sum3 = _mm512_fmadd_ps(d3, d3, sum3);
            pVect1 += 64;
            pVect2 += 64;
        }

        __m512 sum = _mm512_add_ps(_mm512_add_ps(sum0, sum1), _mm512_add_ps(sum2, sum3));

        while (pVect1 < pEnd1) {
            __m512 diff = _mm512_sub_ps(_mm512_loadu_ps(pVect1), _mm512_loadu_ps(pVect2));
            sum = _mm512_fmadd_ps(diff, diff, sum);
            pVect1 += 16;
            pVect2 += 16;
        }

        return _mm512_reduce_add_ps(sum);
    }
#endif

#if defined(USE_SSE)
    static inline float hsum128_ps_l2(__m128 v) {
        __m128 shuf = _mm_movehl_ps(v, v);
        __m128 sums = _mm_add_ps(v, shuf);
        shuf = _mm_shuffle_ps(sums, sums, 1);
        sums = _mm_add_ss(sums, shuf);
        return _mm_cvtss_f32(sums);
    }
#endif

#if defined(USE_AVX)
    static inline float hsum256_ps_l2(__m256 v) {
        __m128 lo = _mm256_castps256_ps128(v);
        __m128 hi = _mm256_extractf128_ps(v, 1);
        return hsum128_ps_l2(_mm_add_ps(lo, hi));
    }

    // Favor using AVX if available.
    static float
    L2SqrSIMD16ExtAVX(const void *pVect1v, const void *pVect2v, const void *qty_ptr) {
        const float *pVect1 = (const float *) pVect1v;
        const float *pVect2 = (const float *) pVect2v;
        size_t qty = *((const size_t *) qty_ptr);
        size_t qty16 = qty >> 4;
        const float *pEnd1 = pVect1 + (qty16 << 4);
        const float *pEnd32 = pVect1 + ((qty >> 5) << 5);

        __m256 sum0 = _mm256_setzero_ps();
        __m256 sum1 = _mm256_setzero_ps();
        __m256 sum2 = _mm256_setzero_ps();
        __m256 sum3 = _mm256_setzero_ps();

        while (pVect1 < pEnd32) {
            __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(pVect1),      _mm256_loadu_ps(pVect2));
            __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(pVect1 + 8),  _mm256_loadu_ps(pVect2 + 8));
            __m256 d2 = _mm256_sub_ps(_mm256_loadu_ps(pVect1 + 16), _mm256_loadu_ps(pVect2 + 16));
            __m256 d3 = _mm256_sub_ps(_mm256_loadu_ps(pVect1 + 24), _mm256_loadu_ps(pVect2 + 24));
#if defined(__FMA__)
            sum0 = _mm256_fmadd_ps(d0, d0, sum0);
            sum1 = _mm256_fmadd_ps(d1, d1, sum1);
            sum2 = _mm256_fmadd_ps(d2, d2, sum2);
            sum3 = _mm256_fmadd_ps(d3, d3, sum3);
#else
            sum0 = _mm256_add_ps(sum0, _mm256_mul_ps(d0, d0));
            sum1 = _mm256_add_ps(sum1, _mm256_mul_ps(d1, d1));
            sum2 = _mm256_add_ps(sum2, _mm256_mul_ps(d2, d2));
            sum3 = _mm256_add_ps(sum3, _mm256_mul_ps(d3, d3));
#endif
            pVect1 += 32;
            pVect2 += 32;
        }

        __m256 sum = _mm256_add_ps(_mm256_add_ps(sum0, sum1), _mm256_add_ps(sum2, sum3));

        if (pVect1 < pEnd1) {
            __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(pVect1),     _mm256_loadu_ps(pVect2));
            __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(pVect1 + 8), _mm256_loadu_ps(pVect2 + 8));
#if defined(__FMA__)
            sum = _mm256_fmadd_ps(d0, d0, sum);
            sum = _mm256_fmadd_ps(d1, d1, sum);
#else
            sum = _mm256_add_ps(sum, _mm256_mul_ps(d0, d0));
            sum = _mm256_add_ps(sum, _mm256_mul_ps(d1, d1));
#endif
        }

        return hsum256_ps_l2(sum);
    }

#endif

#if defined(USE_SSE)

    static float
    L2SqrSIMD16ExtSSE(const void *pVect1v, const void *pVect2v, const void *qty_ptr) {
        const float *pVect1 = (const float *) pVect1v;
        const float *pVect2 = (const float *) pVect2v;
        size_t qty = *((const size_t *) qty_ptr);
        size_t qty16 = qty >> 4;
        const float *pEnd1 = pVect1 + (qty16 << 4);

        __m128 sum0 = _mm_setzero_ps();
        __m128 sum1 = _mm_setzero_ps();
        __m128 sum2 = _mm_setzero_ps();
        __m128 sum3 = _mm_setzero_ps();

        while (pVect1 < pEnd1) {
            __m128 d0 = _mm_sub_ps(_mm_loadu_ps(pVect1),      _mm_loadu_ps(pVect2));
            __m128 d1 = _mm_sub_ps(_mm_loadu_ps(pVect1 + 4),  _mm_loadu_ps(pVect2 + 4));
            __m128 d2 = _mm_sub_ps(_mm_loadu_ps(pVect1 + 8),  _mm_loadu_ps(pVect2 + 8));
            __m128 d3 = _mm_sub_ps(_mm_loadu_ps(pVect1 + 12), _mm_loadu_ps(pVect2 + 12));
#if defined(__FMA__)
            sum0 = _mm_fmadd_ps(d0, d0, sum0);
            sum1 = _mm_fmadd_ps(d1, d1, sum1);
            sum2 = _mm_fmadd_ps(d2, d2, sum2);
            sum3 = _mm_fmadd_ps(d3, d3, sum3);
#else
            sum0 = _mm_add_ps(sum0, _mm_mul_ps(d0, d0));
            sum1 = _mm_add_ps(sum1, _mm_mul_ps(d1, d1));
            sum2 = _mm_add_ps(sum2, _mm_mul_ps(d2, d2));
            sum3 = _mm_add_ps(sum3, _mm_mul_ps(d3, d3));
#endif
            pVect1 += 16;
            pVect2 += 16;
        }

        __m128 sum = _mm_add_ps(_mm_add_ps(sum0, sum1), _mm_add_ps(sum2, sum3));
        return hsum128_ps_l2(sum);
    }
#endif

#if defined(USE_SSE) || defined(USE_AVX) || defined(USE_AVX512)
    DISTFUNC<float> L2SqrSIMD16Ext = L2SqrSIMD16ExtSSE;

    static float
    L2SqrSIMD16ExtResiduals(const void *pVect1v, const void *pVect2v, const void *qty_ptr) {
        size_t qty = *((size_t *) qty_ptr);
        size_t qty16 = qty >> 4 << 4;
        float res = L2SqrSIMD16Ext(pVect1v, pVect2v, &qty16);
        float *pVect1 = (float *) pVect1v + qty16;
        float *pVect2 = (float *) pVect2v + qty16;

        size_t qty_left = qty - qty16;
        float res_tail = L2Sqr(pVect1, pVect2, &qty_left);
        return (res + res_tail);
    }
#endif


#if defined(USE_SSE)
    static float
    L2SqrSIMD4Ext(const void *pVect1v, const void *pVect2v, const void *qty_ptr) {
        const float *pVect1 = (const float *) pVect1v;
        const float *pVect2 = (const float *) pVect2v;
        size_t qty = *((const size_t *) qty_ptr);

        size_t qty4 = qty >> 2;
        const float *pEnd1 = pVect1 + (qty4 << 2);
        const float *pEnd16 = pVect1 + ((qty >> 4) << 4);

        __m128 sum0 = _mm_setzero_ps();
        __m128 sum1 = _mm_setzero_ps();
        __m128 sum2 = _mm_setzero_ps();
        __m128 sum3 = _mm_setzero_ps();

        while (pVect1 < pEnd16) {
            __m128 d0 = _mm_sub_ps(_mm_loadu_ps(pVect1),      _mm_loadu_ps(pVect2));
            __m128 d1 = _mm_sub_ps(_mm_loadu_ps(pVect1 + 4),  _mm_loadu_ps(pVect2 + 4));
            __m128 d2 = _mm_sub_ps(_mm_loadu_ps(pVect1 + 8),  _mm_loadu_ps(pVect2 + 8));
            __m128 d3 = _mm_sub_ps(_mm_loadu_ps(pVect1 + 12), _mm_loadu_ps(pVect2 + 12));
#if defined(__FMA__)
            sum0 = _mm_fmadd_ps(d0, d0, sum0);
            sum1 = _mm_fmadd_ps(d1, d1, sum1);
            sum2 = _mm_fmadd_ps(d2, d2, sum2);
            sum3 = _mm_fmadd_ps(d3, d3, sum3);
#else
            sum0 = _mm_add_ps(sum0, _mm_mul_ps(d0, d0));
            sum1 = _mm_add_ps(sum1, _mm_mul_ps(d1, d1));
            sum2 = _mm_add_ps(sum2, _mm_mul_ps(d2, d2));
            sum3 = _mm_add_ps(sum3, _mm_mul_ps(d3, d3));
#endif
            pVect1 += 16;
            pVect2 += 16;
        }

        __m128 sum = _mm_add_ps(_mm_add_ps(sum0, sum1), _mm_add_ps(sum2, sum3));

        while (pVect1 < pEnd1) {
            __m128 diff = _mm_sub_ps(_mm_loadu_ps(pVect1), _mm_loadu_ps(pVect2));
#if defined(__FMA__)
            sum = _mm_fmadd_ps(diff, diff, sum);
#else
            sum = _mm_add_ps(sum, _mm_mul_ps(diff, diff));
#endif
            pVect1 += 4;
            pVect2 += 4;
        }
        return hsum128_ps_l2(sum);
    }

    static float
    L2SqrSIMD4ExtResiduals(const void *pVect1v, const void *pVect2v, const void *qty_ptr) {
        size_t qty = *((size_t *) qty_ptr);
        size_t qty4 = qty >> 2 << 2;

        float res = L2SqrSIMD4Ext(pVect1v, pVect2v, &qty4);
        size_t qty_left = qty - qty4;

        float *pVect1 = (float *) pVect1v + qty4;
        float *pVect2 = (float *) pVect2v + qty4;
        float res_tail = L2Sqr(pVect1, pVect2, &qty_left);

        return (res + res_tail);
    }
#endif

    class L2Space : public SpaceInterface<float> {

        DISTFUNC<float> fstdistfunc_;
        size_t data_size_;
        size_t dim_;
    public:
        L2Space(size_t dim) {
            fstdistfunc_ = L2Sqr;
            // We block SIMD optimization.
            /*
    #if defined(USE_SSE) || defined(USE_AVX) || defined(USE_AVX512)
            std::cout << "Using SSE!" << std::endl;
        #if defined(USE_AVX512)
            if (AVX512Capable())
                L2SqrSIMD16Ext = L2SqrSIMD16ExtAVX512;
            else if (AVXCapable())
                L2SqrSIMD16Ext = L2SqrSIMD16ExtAVX;
        #elif defined(USE_AVX)
            if (AVXCapable())
                L2SqrSIMD16Ext = L2SqrSIMD16ExtAVX;
        #endif

            if (dim % 16 == 0)
                fstdistfunc_ = L2SqrSIMD16Ext;
            else if (dim % 4 == 0)
                fstdistfunc_ = L2SqrSIMD4Ext;
            else if (dim > 16)
                fstdistfunc_ = L2SqrSIMD16ExtResiduals;
            else if (dim > 4)
                fstdistfunc_ = L2SqrSIMD4ExtResiduals;
            std::cout << fstdistfunc_ << std::endl;
    #endif
            */
            dim_ = dim;
            data_size_ = dim * sizeof(float);
        }

        size_t get_data_size() {
            return data_size_;
        }

        DISTFUNC<float> get_dist_func() {
            return fstdistfunc_;
        }

        void *get_dist_func_param() {
            return &dim_;
        }

        ~L2Space() {}
    };

    static int
    L2SqrI4x(const void *__restrict pVect1, const void *__restrict pVect2, const void *__restrict qty_ptr) {

        size_t qty = *((size_t *) qty_ptr);
        int res = 0;
        unsigned char *a = (unsigned char *) pVect1;
        unsigned char *b = (unsigned char *) pVect2;

        qty = qty >> 2;
        for (size_t i = 0; i < qty; i++) {

            res += ((*a) - (*b)) * ((*a) - (*b));
            a++;
            b++;
            res += ((*a) - (*b)) * ((*a) - (*b));
            a++;
            b++;
            res += ((*a) - (*b)) * ((*a) - (*b));
            a++;
            b++;
            res += ((*a) - (*b)) * ((*a) - (*b));
            a++;
            b++;
        }
        return (res);
    }

    static int L2SqrI(const void* __restrict pVect1, const void* __restrict pVect2, const void* __restrict qty_ptr) {
        size_t qty = *((size_t*)qty_ptr);
        int res = 0;
        unsigned char* a = (unsigned char*)pVect1;
        unsigned char* b = (unsigned char*)pVect2;

        for(size_t i = 0; i < qty; i++)
        {
            res += ((*a) - (*b)) * ((*a) - (*b));
            a++;
            b++;
        }
        return (res);
    }

    class L2SpaceI : public SpaceInterface<int> {

        DISTFUNC<int> fstdistfunc_;
        size_t data_size_;
        size_t dim_;
    public:
        L2SpaceI(size_t dim) {
            if(dim % 4 == 0) {
                fstdistfunc_ = L2SqrI4x;
            }
            else {
                fstdistfunc_ = L2SqrI;
            }
            dim_ = dim;
            data_size_ = dim * sizeof(unsigned char);
        }

        size_t get_data_size() {
            return data_size_;
        }

        DISTFUNC<int> get_dist_func() {
            return fstdistfunc_;
        }

        void *get_dist_func_param() {
            return &dim_;
        }

        ~L2SpaceI() {}
    };


}
