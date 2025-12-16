package com.visionia.service;

import com.visionia.dto.AiPredictResponse;
import com.visionia.dto.AnalyzeResponse;
import com.visionia.model.AnalysisResult;
import com.visionia.repository.AnalysisResultRepository;
import lombok.RequiredArgsConstructor;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.core.io.ByteArrayResource;
import org.springframework.http.MediaType;
import org.springframework.http.client.MultipartBodyBuilder;
import org.springframework.stereotype.Service;
import org.springframework.web.reactive.function.BodyInserters;
import org.springframework.web.reactive.function.client.ExchangeStrategies;
import org.springframework.web.reactive.function.client.WebClient;
import org.springframework.web.reactive.function.client.WebClientResponseException;

import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.time.OffsetDateTime;
import java.util.Base64;
import java.util.UUID;

@Service
@RequiredArgsConstructor
public class AnalysisService {

    private final AnalysisResultRepository repository;

    @Value("${app.ai.base-url}")
    private String aiBaseUrl;

    @Value("${app.storage.dir:storage}")
    private String storageDir;

    public AnalyzeResponse analyze(byte[] imageBytes, String originalFilename) throws Exception {

        if (imageBytes == null || imageBytes.length == 0) {
            throw new IllegalArgumentException("Fichier image vide.");
        }

        Path storagePath = Paths.get(storageDir).toAbsolutePath();
        Files.createDirectories(storagePath);

        String ext = guessExtension(originalFilename);
        String uid = UUID.randomUUID().toString();

        Path imagePath = storagePath.resolve("img_" + uid + ext);
        Path maskPath  = storagePath.resolve("mask_" + uid + ".png");

        Files.write(imagePath, imageBytes);

        AiPredictResponse ai = callAi(imageBytes, originalFilename);

        if (ai == null) throw new RuntimeException("Réponse IA null.");
        if (ai.getMaskPngBase64() == null || ai.getMaskPngBase64().isBlank()) {
            throw new RuntimeException("mask_png_base64 vide dans la réponse IA.");
        }

        byte[] maskBytes;
        try {
            maskBytes = Base64.getDecoder().decode(ai.getMaskPngBase64());
        } catch (IllegalArgumentException e) {
            throw new RuntimeException("mask_png_base64 invalide (Base64).", e);
        }
        Files.write(maskPath, maskBytes);

        AnalysisResult entity = new AnalysisResult();
        entity.setCreatedAt(java.time.Instant.now());
        entity.setFissureAreaPercent(ai.getFissureAreaPercent());
        entity.setSeverity(ai.getSeverity());
        entity.setImagePath(imagePath.toString());
        entity.setMaskPath(maskPath.toString());

        entity = repository.save(entity);

        AnalyzeResponse resp = new AnalyzeResponse();
        resp.setId(entity.getId());
        resp.setFissureAreaPercent(entity.getFissureAreaPercent());
        resp.setSeverity(entity.getSeverity());
        resp.setImagePath(entity.getImagePath());
        resp.setMaskPath(entity.getMaskPath());
        return resp;
    }

    private AiPredictResponse callAi(byte[] imageBytes, String filename) {

        // ✅ IMPORTANT : augmente la taille max bufferisée (sinon DataBufferLimitException)
        ExchangeStrategies strategies = ExchangeStrategies.builder()
                .codecs(cfg -> cfg.defaultCodecs().maxInMemorySize(20 * 1024 * 1024)) // 20MB
                .build();

        WebClient client = WebClient.builder()
                .baseUrl(aiBaseUrl)
                .exchangeStrategies(strategies)
                .build();

        MultipartBodyBuilder body = new MultipartBodyBuilder();
        body.part("file", new ByteArrayResource(imageBytes) {
                    @Override
                    public String getFilename() {
                        return (filename != null && !filename.isBlank()) ? filename : "image.jpg";
                    }
                })
                .contentType(MediaType.APPLICATION_OCTET_STREAM);

        try {
            return client.post()
                    .uri("/predict")
                    .contentType(MediaType.MULTIPART_FORM_DATA)
                    .body(BodyInserters.fromMultipartData(body.build()))
                    .retrieve()
                    .bodyToMono(AiPredictResponse.class)
                    .block();
        } catch (WebClientResponseException e) {
            // si l'IA renvoie 4xx/5xx, on remonte le body pour debug
            throw new RuntimeException("Erreur IA: HTTP " + e.getStatusCode() + " -> " + e.getResponseBodyAsString(), e);
        }
    }

    private String guessExtension(String filename) {
        if (filename == null) return ".jpg";
        String f = filename.toLowerCase();
        if (f.endsWith(".png")) return ".png";
        if (f.endsWith(".jpeg")) return ".jpeg";
        if (f.endsWith(".jpg")) return ".jpg";
        return ".jpg";
    }
}
