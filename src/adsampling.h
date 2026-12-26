

/*
The file is the core of the ADSampling algorithm. 
We have included detailed comments in the function dist_comp. 
Note that in the whole algorithm we do not calculate the square root of the distances.
*/

#include <cmath>
#include <limits>
#include <queue>
#include <vector>
#include <iostream>

using namespace std;

namespace adsampling{

unsigned int D = 960; // The dimensionality of the dataset. 
float epsilon0 = 2.1;  // epsilon0 - by default 2.1, recommended in [1.0,4.0], valid in in [0, +\infty) 
unsigned int delta_d = 32; // dimension sampling for every delta_d dimensions.

long double distance_time = 0;
unsigned long long tot_dimension = 0;
unsigned long long tot_dist_calculation = 0;
unsigned long long tot_full_dist = 0;

void clear(){
    distance_time = 0;
    tot_dimension = 0;
    tot_dist_calculation = 0;
    tot_full_dist = 0;
}

// The hypothesis testing checks whether \sqrt{D/d} dis' > (1 +  epsilon0 / \sqrt{d}) * r.
// We equivalently check whether dis' > \sqrt{d/D} * (1 +  epsilon0 / \sqrt{d}) * r.
inline float ratio(const int &D, const int &i){
    if(i == D)return 1.0;
    double factor = 1.0 + epsilon0 / std::sqrt(i);
    return 1.0 * i / D * factor * factor;
}    

/*
    float dist_comp(const float&, const void *, const void *, float, int) is a generic function for DCOs.
    
    When D, epsilon_0 and delta_d can be pre-determined, it is highly suggested to define them as constexpr and provide dataset-specific functions.
*/
float dist_comp(const float& dis, const void *data, const void *query, 
                    float res = 0, int i = 0){
    // If the algorithm starts a non-zero dimensionality (i.e., the case of IVF++), we conduct the hypothesis testing immediately. 
    if(i && res >= dis * ratio(D, i)){
#ifdef COUNT_DIMENSION            
        tot_dimension += i;
#endif
        return -res * D / i;
    }
    float * q = (float *) query;
    float * d = (float *) data;
    
    while(i < D){
        // It continues to sample additional delta_d dimensions. 
        int check = std::min(delta_d, D-i);
        i += check;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        int j = 0;
        for(; j + 4 <= check; j += 4){
            float t0 = d[0] - q[0];
            float t1 = d[1] - q[1];
            float t2 = d[2] - q[2];
            float t3 = d[3] - q[3];
            s0 += t0 * t0;
            s1 += t1 * t1;
            s2 += t2 * t2;
            s3 += t3 * t3;
            d += 4;
            q += 4;
        }
        float chunk = (s0 + s1) + (s2 + s3);
        for(; j < check; j++){
            float t = *d - *q;
            d ++;
            q ++;
            chunk += t * t;  
        }
        res += chunk;
        // Hypothesis tesing
        if(res >= dis * ratio(D, i)){
#ifdef COUNT_DIMENSION            
            tot_dimension += i;
#endif                
            // If the null hypothesis is reject, we return the approximate distance.
            // We return -dis' to indicate that it's a negative object.
            return -res * D / i;
        }
    }
#ifdef COUNT_DIMENSION            
        tot_dimension += D;
#endif    
    // We return the exact distance when we have sampled all the dimensions.
    return res;
}

};

float sqr_dist(float* a, float* b, int D){
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    int i = 0;
    for(; i + 4 <= D; i += 4){
        float t0 = a[i]     - b[i];
        float t1 = a[i + 1] - b[i + 1];
        float t2 = a[i + 2] - b[i + 2];
        float t3 = a[i + 3] - b[i + 3];
        s0 += t0 * t0;
        s1 += t1 * t1;
        s2 += t2 * t2;
        s3 += t3 * t3;
    }
    float ret = (s0 + s1) + (s2 + s3);
    for(; i < D; i++){
        float tmp = a[i] - b[i];
        ret += tmp * tmp;
    }
    return ret;
}

