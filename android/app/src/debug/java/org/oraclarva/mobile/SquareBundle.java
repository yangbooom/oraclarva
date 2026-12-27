package org.oraclarva.mobile;

import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.zip.ZipEntry;
import java.util.zip.ZipFile;

/** Debug-only local square98-v1 assets. Use on a worker with an app-private cache. */
final class SquareBundle implements AutoCloseable {
    private static final String ZIP = "56b73b729b64d7475316076c915575052e3378048ddc457478ead29f69944b02";
    private static final String MANIFEST = "c7560e50e2e13192e5510b6e4c79fd204166e059c771188dfaabeb041705cee4";
    private static final String[] INPUTS = {"axial","axial.bridge","axial.feedback","body.params",
        "body.xml","brain.orn","cast","cast.hold","cast.steer","muscles.map","thoracic.lif","brain.olb"};
    final Path directory;
    String expectedPrefix;

    private SquareBundle(Path directory) { this.directory = directory; }

    private static byte[] digest(InputStream input, OutputStream copy, long size) throws IOException {
        MessageDigest hash;
        try { hash = MessageDigest.getInstance("SHA-256"); }
        catch (NoSuchAlgorithmException error) { throw new AssertionError(error); }
        byte[] buf = new byte[65536];
        int n;
        while ((n=input.read(buf)) != -1) {
            size -= n;
            if (size<0) throw new IOException("long square input");
            hash.update(buf,0,n);
            if (copy!=null) copy.write(buf,0,n);
        }
        if (size!=0) throw new IOException("short square input");
        return hash.digest();
    }

    static String hex(byte[] bytes) {
        StringBuilder text = new StringBuilder(64);
        for (byte b : bytes) text.append(Integer.toHexString((b&255)+256).substring(1));
        return text.toString();
    }

    private static ZipEntry member(ZipFile zip, String name) throws IOException {
        ZipEntry entry = zip.getEntry(name);
        if (entry==null || entry.getMethod()!=ZipEntry.STORED || entry.getSize()<1 ||
            entry.getSize()>2000000 || entry.getCompressedSize()!=entry.getSize())
            throw new IOException("invalid square member "+name);
        return entry;
    }

    static SquareBundle open(File archive, File cache, String key) throws IOException {
        if (key==null || !key.matches("[01]-[0-5]-[01]-[0-3]"))
            throw new IllegalArgumentException("invalid square trial");
        if (!archive.isFile() || !archive.equals(archive.getCanonicalFile()) || archive.length()!=111788635L)
            throw new IOException("invalid square archive");
        try (InputStream in = Files.newInputStream(archive.toPath())) {
            if (!ZIP.equals(hex(digest(in,null,111788635L)))) throw new IOException("unknown square archive");
        }
        SquareBundle result = new SquareBundle(Files.createTempDirectory(cache.toPath(),"square98-"));
        try {
            try (ZipFile zip = new ZipFile(archive)) {
                if (zip.size()!=163) throw new IOException("wrong square member count");
                ZipEntry meta = member(zip,"manifest.json");
                java.io.ByteArrayOutputStream bytes = new java.io.ByteArrayOutputStream();
                try (InputStream in = zip.getInputStream(meta)) {
                    if (!MANIFEST.equals(hex(digest(in,bytes,24485)))) throw new IOException("wrong square manifest");
                }
                // Only the pinned, canonical JSON above is accepted. Never use archive names as paths.
                String manifest = new String(bytes.toByteArray(),StandardCharsets.US_ASCII);
                String marker = "\""+key+"\":{\"prefix_sha256\":\"";
                int start = manifest.indexOf(marker);
                if (start<0) throw new IOException("missing square prefix");
                start += marker.length();
                result.expectedPrefix = manifest.substring(start,start+64);
                for (String name : INPUTS) {
                    String src = name.equals("brain.olb") ? "graphs/"+key+".olb" : "seed"+key.charAt(2)+"/"+name;
                    ZipEntry item = member(zip,src);
                    try (InputStream in = zip.getInputStream(item);
                         OutputStream out = Files.newOutputStream(result.directory.resolve(name),StandardOpenOption.CREATE_NEW)) {
                        String hash = hex(digest(in,out,item.getSize()));
                        if (!manifest.contains("\""+src+"\":\""+hash+"\""))
                            throw new IOException("wrong square data "+src);
                    }
                }
            }
            return result;
        } catch (IOException | RuntimeException | Error failure) {
            try { result.close(); } catch (IOException cleanup) { failure.addSuppressed(cleanup); }
            throw failure;
        }
    }

    @Override public void close() throws IOException {
        for (String name : INPUTS) Files.deleteIfExists(directory.resolve(name));
        Files.deleteIfExists(directory);
    }
}
