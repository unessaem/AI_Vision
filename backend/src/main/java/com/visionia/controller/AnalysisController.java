package com.visionia.controller;

import com.visionia.dto.AnalyzeResponse;
import com.visionia.model.AnalysisResult;
import com.visionia.repository.AnalysisResultRepository;
import com.visionia.service.AnalysisService;
import lombok.RequiredArgsConstructor;
import org.springframework.http.MediaType;
import org.springframework.web.bind.annotation.*;
import org.springframework.web.multipart.MultipartFile;

import java.util.List;

@RestController
@RequiredArgsConstructor
public class AnalysisController {

    private final AnalysisService analysisService;
    private final AnalysisResultRepository repository;

    @PostMapping(
            value = "/analyze/image",
            consumes = MediaType.MULTIPART_FORM_DATA_VALUE
    )
    public AnalyzeResponse analyzeImage(
            @RequestPart("file") MultipartFile file
    ) throws Exception {
        return analysisService.analyze(
                file.getBytes(),
                file.getOriginalFilename()
        );
    }

    @GetMapping("/results/{id}")
    public AnalysisResult getResult(@PathVariable Long id) {
        return repository.findById(id).orElseThrow();
    }

    @GetMapping("/history")
    public List<AnalysisResult> history() {
        return repository.findAll();
    }
}
