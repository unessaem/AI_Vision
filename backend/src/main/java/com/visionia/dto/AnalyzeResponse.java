package com.visionia.dto;

import lombok.Data;

@Data
public class AnalyzeResponse {

    private Long id;
    private double fissureAreaPercent;
    private String severity;
    private String imagePath;
    private String maskPath;
}
