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
package net.dreamlu.mica.ai.plate;

import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtSession;
import net.dreamlu.mica.ai.plate.config.PlateConfig;
import net.dreamlu.mica.ai.plate.recognition.PlateClassifier;
import net.dreamlu.mica.ai.plate.util.PlateImageUtils;
import nu.pattern.OpenCV;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIf;
import org.opencv.core.Mat;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;

import static org.assertj.core.api.Assertions.assertThat;

/**
 * 车牌颜色分类器集成测试。
 *
 * <p>钉住官方 {@code common/typedef.py} 的标签顺序：{@code 0 = 蓝、1 = 绿、2 = 黄}，
 * 以及官方 {@code inference/classification.py} 的预处理契约（BGR 通道 + /255）。
 * 素材取自 HyperLPR3 上游 {@code resource/images/rec_crop/}（Apache-2.0），
 * 每张裁剪图对应一种底色的真实车牌。
 */
@EnabledIf("isModelPresent")
class PlateClassifierTest {

    private static final Path CLS_PATH = repoPath("model-tools/plate/models/litemodel_cls_96x_r1.onnx");
    private static final Path DET_PATH = repoPath("model-tools/plate/models/y5fu_320x_sim.onnx");
    private static final Path REC_PATH = repoPath("model-tools/plate/models/rpv3_mdict_160_r3.onnx");

    private static Path repoPath(String relativePath) {
        Path dir = Paths.get("").toAbsolutePath();
        while (dir != null && !Files.exists(dir.resolve("model-tools"))) {
            dir = dir.getParent();
        }
        return dir == null ? Paths.get(relativePath) : dir.resolve(relativePath);
    }

    static boolean isModelPresent() {
        return Files.exists(CLS_PATH);
    }

    @BeforeAll
    static void loadNative() {
        OpenCV.loadLocally();
    }

    @Test
    void classifyBluePlateReturnsBlueIndex() {
        assertThat(classify("/images/plate_blue_1.jpg")).isEqualTo(PlateClassifier.BLUE);
        assertThat(classify("/images/plate_blue_2.jpg")).isEqualTo(PlateClassifier.BLUE);
    }

    @Test
    void classifyGreenPlateReturnsGreenIndex() {
        assertThat(classify("/images/plate_green_1.jpg")).isEqualTo(PlateClassifier.GREEN);
    }

    @Test
    void classifyYellowPlateReturnsYellowIndex() {
        assertThat(classify("/images/plate_yellow_1.jpg")).isEqualTo(PlateClassifier.YELLOW);
    }

    @Test
    void colorIndexesFollowOfficialOrder() {
        // 官方 PLATE_TYPE_BLUE / PLATE_TYPE_GREEN / PLATE_TYPE_YELLOW
        assertThat(PlateClassifier.BLUE).isEqualTo(0);
        assertThat(PlateClassifier.GREEN).isEqualTo(1);
        assertThat(PlateClassifier.YELLOW).isEqualTo(2);
    }

    private static int classify(String resource) {
        PlateConfig config = PlateConfig.builder()
            .detectionModelPath(DET_PATH.toString())
            .recognitionModelPath(REC_PATH.toString())
            .classificationModelPath(CLS_PATH.toString())
            .build();
        OrtEnvironment env = OrtEnvironment.getEnvironment();
        try (OrtSession.SessionOptions options = new OrtSession.SessionOptions();
             PlateClassifier classifier = new PlateClassifier(env, config, options)) {
            Mat bgr = PlateImageUtils.byteArrayToMat(loadResource(resource));
            try {
                return classifier.classify(bgr);
            } finally {
                bgr.release();
            }
        }
    }

    private static byte[] loadResource(String resource) {
        try (InputStream in = PlateClassifierTest.class.getResourceAsStream(resource)) {
            assertThat(in).as("test image %s on classpath", resource).isNotNull();
            ByteArrayOutputStream out = new ByteArrayOutputStream();
            byte[] buffer = new byte[8192];
            int n;
            while ((n = in.read(buffer)) != -1) {
                out.write(buffer, 0, n);
            }
            return out.toByteArray();
        } catch (IOException e) {
            throw new IllegalStateException("读取测试图片失败: " + resource, e);
        }
    }
}
