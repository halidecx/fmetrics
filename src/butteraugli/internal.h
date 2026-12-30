/*
 * Copyright © 2026, Halide Compression, LLC.
 * All Rights Reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at:
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#ifndef BUTTERAUGLI_INTERNAL_H
#define BUTTERAUGLI_INTERNAL_H

#include <stdint.h>
#include <stddef.h>

#include "../common/mem.h"
#include "../common/srgb.h"

#define restrict __restrict__

#define W_MF_MALTA 37.0819870399
#define NORM_1_MF 130262059.556
#define W_MF_MALTA_X 8246.75321353
#define NORM1_MF_X 1009002.70582
#define W_HF_MALTA 18.7237414387
#define NORM_1_HF 4498534.45232
#define W_HF_MALTA_X 6923.99476109
#define NORM_1_HF_X 8051.15833247
#define W_UHF_MALTA 1.10039032555
#define NORM_1_UHF 71.7800275169
#define W_UHF_MALTA_X 173.5
#define NORM_1_UHF_X 5.0
#define GLOBAL_SCALE 1.0f / (17.83f * 0.79079917404f)

static const double WMUL[9] = {
    400.0, 1.50815703118, 0.0,
    2150.0, 10.6195433239, 16.2176043152,
    29.2353797994, 0.844626970982, 0.703646627719,
};

typedef struct ImageF {
    size_t x, y;
    float *p;
} ImageF;

typedef struct Image3F {
    ImageF c[3];
} Image3F;

typedef struct PsychoImage {
    ImageF uhf[2], hf[2];
    Image3F mf, lf;
} PsychoImage;

typedef struct BlurKernel {
    float sigma;
    int diff, len;
    float scale;
    float k[33];
} BlurKernel;

static const BlurKernel BLUR_KERNELS[] = {
    {1.2f, 2, 5, 0.343406479f,
     {0.249352209f, 0.706648278f, 1.0f, 0.706648278f, 0.249352209f}},
    {1.56416327805f, 3, 7, 0.261008167f,
     {0.158931483f, 0.441552344f, 0.815165045f, 1.0f,
      0.815165045f, 0.441552344f, 0.158931483f}},
    {2.7f, 6, 13, 0.150077755f,
     {0.0846579886f, 0.180021743f, 0.33373978f, 0.539407507f,
      0.760067205f, 0.933712125f, 1.0f, 0.933712125f,
      0.760067205f, 0.539407507f, 0.33373978f, 0.180021743f,
      0.0846579886f}},
    {3.22489901262f, 7, 15, 0.126172691f,
     {0.0948199735f, 0.177147313f, 0.300614633f, 0.463368466f,
      0.648759368f, 0.825052565f, 0.953060356f, 1.0f,
      0.953060356f, 0.825052565f, 0.648759368f, 0.463368466f,
      0.300614633f, 0.177147313f, 0.0948199735f}},
    {7.15593339443f, 16, 33, 0.0569467806f,
     {0.0821145902f, 0.111141753f, 0.147520734f, 0.192020588f,
      0.245110229f, 0.30682729f, 0.376656478f, 0.453435802f,
      0.535309662f, 0.619745335f, 0.703623537f, 0.783405038f,
      0.855364596f, 0.915872649f, 0.961696018f, 0.990283298f,
      1.0f, 0.990283298f, 0.961696018f, 0.915872649f,
      0.855364596f, 0.783405038f, 0.703623537f, 0.619745335f,
      0.535309662f, 0.453435802f, 0.376656478f, 0.30682729f,
      0.245110229f, 0.192020588f, 0.147520734f, 0.111141753f,
      0.0821145902f}},
};

#endif /* BUTTERAUGLI_INTERNAL_H */
