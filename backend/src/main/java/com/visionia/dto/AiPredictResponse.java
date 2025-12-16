package com.visionia.dto;

import com.fasterxml.jackson.annotation.JsonProperty;
import lombok.Data;

@Data
public class AiPredictResponse {

    @JsonProperty("fissure_area_percent")
    private double fissureAreaPercent;

    private String severity;

    @JsonProperty("mask_png_base64")
    private String maskPngBase64;
}
