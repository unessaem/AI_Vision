package com.visionia.service;

import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Service;

import java.io.IOException;
import java.nio.file.*;
import java.util.Base64;

@Service
public class StorageService {

    private final Path root;

    public StorageService(@Value("${app.storage.dir}") String dir) throws IOException {
        this.root = Paths.get(dir).toAbsolutePath().normalize();
        Files.createDirectories(this.root.resolve("images"));
        Files.createDirectories(this.root.resolve("masks"));
    }

    public String saveImage(byte[] bytes, String filename) throws IOException {
        String safe = filename.replaceAll("[^a-zA-Z0-9._-]", "_");
        Path out = root.resolve("images")
                .resolve(System.currentTimeMillis() + "_" + safe);
        Files.write(out, bytes, StandardOpenOption.CREATE_NEW);
        return out.toString();
    }

    public String saveMaskBase64Png(String base64Png, String baseName) throws IOException {
        byte[] png = Base64.getDecoder().decode(base64Png);
        String safe = baseName.replaceAll("[^a-zA-Z0-9._-]", "_");
        Path out = root.resolve("masks")
                .resolve(System.currentTimeMillis() + "_" + safe + "_mask.png");
        Files.write(out, png, StandardOpenOption.CREATE_NEW);
        return out.toString();
    }
}
