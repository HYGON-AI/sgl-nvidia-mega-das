// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// Modified by Hygon Information Technology Co., Ltd., 2026.
//
// CUDA's <math_constants.h>, which the megakernel sources include for its constants.

#pragma once

#ifndef CUDART_INF_F
#define CUDART_INF_F (__int_as_float(0x7f800000))
#endif
#ifndef CUDART_NAN_F
#define CUDART_NAN_F (__int_as_float(0x7fc00000))
#endif
