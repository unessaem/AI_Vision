package com.visionia.model;

import jakarta.persistence.*;
import lombok.*;
import java.time.Instant;

@Getter
@Setter
@NoArgsConstructor
@AllArgsConstructor
@Builder
@Entity
@Table(name = "analysis_result")
public class AnalysisResult {

    @Id
    @GeneratedValue(strategy = GenerationType.IDENTITY)
    private Long id;

    @Column(nullable = false)
    private String imagePath;

    @Column(nullable = false)
    private String maskPath;

    @Column(nullable = false)
    private Double fissureAreaPercent;

    @Column(nullable = false)
    private String severity;

    @Column(nullable = false)
    private Instant createdAt;
}
