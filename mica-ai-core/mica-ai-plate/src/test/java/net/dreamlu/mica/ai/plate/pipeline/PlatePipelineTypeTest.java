/*
 * Copyright (c) 2019-2029, Dreamlu 卢春梦 (596392912@qq.com & dreamlu.net).
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package net.dreamlu.mica.ai.plate.pipeline;

import net.dreamlu.mica.ai.plate.model.PlateType;
import org.junit.jupiter.api.Test;

import static org.assertj.core.api.Assertions.assertThat;

/**
 * 判型规则单测（不依赖模型，始终参与 CI）。
 *
 * <p>钉住官方 {@code common/typedef.py::code_filter} 的规则顺序，
 * 以及颜色分类索引 → 车牌类型的映射（0 蓝 / 1 绿 / 2 黄）。
 */
class PlatePipelineTypeTest {

    @Test
    void colorIndexZeroMapsToBlue() {
        assertThat(PlatePipeline.resolveColorType(0, 0)).isEqualTo(PlateType.BLUE);
        assertThat(PlatePipeline.resolveColorType(0, 1)).isEqualTo(PlateType.BLUE);
    }

    @Test
    void colorIndexOneMapsToGreen() {
        assertThat(PlatePipeline.resolveColorType(1, 0)).isEqualTo(PlateType.GREEN);
        assertThat(PlatePipeline.resolveColorType(1, 1)).isEqualTo(PlateType.GREEN);
    }

    @Test
    void colorIndexTwoMapsToYellowByLayer() {
        assertThat(PlatePipeline.resolveColorType(2, 0)).isEqualTo(PlateType.YELLOW_SINGLE);
        assertThat(PlatePipeline.resolveColorType(2, 1)).isEqualTo(PlateType.YELLOW_DOUBLE);
    }

    @Test
    void unknownColorIndexFallsBackToUnknown() {
        assertThat(PlatePipeline.resolveColorType(3, 0)).isEqualTo(PlateType.UNKNOWN);
        assertThat(PlatePipeline.resolveColorType(-1, 0)).isEqualTo(PlateType.UNKNOWN);
    }

    @Test
    void codeFilterDetectsPolicePlateByWjPrefix() {
        assertThat(PlatePipeline.codeFilter("WJ12345")).isEqualTo(PlateType.WHITE_POLICE);
    }

    @Test
    void codeFilterDetectsGreenPlateByEightLength() {
        assertThat(PlatePipeline.codeFilter("苏ED51712")).isEqualTo(PlateType.GREEN);
    }

    @Test
    void codeFilterDetectsBluePlateByStudentChar() {
        assertThat(PlatePipeline.codeFilter("京A123学")).isEqualTo(PlateType.BLUE);
    }

    @Test
    void codeFilterDetectsHongKongMacaoByKeyword() {
        assertThat(PlatePipeline.codeFilter("港A1234")).isEqualTo(PlateType.HONG_KONG_MACAO);
        assertThat(PlatePipeline.codeFilter("澳A1234")).isEqualTo(PlateType.HONG_KONG_MACAO);
        assertThat(PlatePipeline.codeFilter("粤Z12345")).isEqualTo(PlateType.HONG_KONG_MACAO);
    }

    @Test
    void codeFilterDetectsPolicePlateByPoliceChar() {
        assertThat(PlatePipeline.codeFilter("京A123警")).isEqualTo(PlateType.WHITE_POLICE);
    }

    @Test
    void codeFilterFallsBackToUnknownForNormalPlate() {
        assertThat(PlatePipeline.codeFilter("苏E05172")).isEqualTo(PlateType.UNKNOWN);
    }

    @Test
    void codeFilterFallsBackToUnknownForEmptyCode() {
        assertThat(PlatePipeline.codeFilter("")).isEqualTo(PlateType.UNKNOWN);
        assertThat(PlatePipeline.codeFilter(null)).isEqualTo(PlateType.UNKNOWN);
    }
}
