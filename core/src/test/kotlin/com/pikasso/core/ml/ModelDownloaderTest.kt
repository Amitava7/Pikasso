package com.pikasso.core.ml

import kotlin.test.AfterTest
import kotlin.test.BeforeTest
import kotlin.test.Test
import java.io.ByteArrayOutputStream
import java.io.File
import java.net.HttpURLConnection
import java.net.InetAddress
import java.net.ServerSocket
import java.net.Socket
import java.net.URL
import java.nio.file.Files
import java.security.MessageDigest
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream
import kotlin.concurrent.thread
import kotlin.random.Random
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertTrue

/** Resume, integrity and archive handling of the model downloader against a local HTTP server. */
class ModelDownloaderTest {
    private lateinit var server: ServerSocket
    private lateinit var dir: File
    private val files = HashMap<String, ByteArray>()
    private val rangesSeen = java.util.Collections.synchronizedList(ArrayList<String?>())
    @Volatile private var honourRange = true
    @Volatile private var cutAfter = -1

    /** A minimal HTTP/1.1 file server with Range support (the JDK's HttpServer is not on Android's test classpath). */
    @BeforeTest
    fun setUp() {
        dir = Files.createTempDirectory("models").toFile()
        server = ServerSocket(0, 50, InetAddress.getLoopbackAddress())
        thread(isDaemon = true) {
            while (!server.isClosed) {
                val socket = runCatching { server.accept() }.getOrNull() ?: break
                thread(isDaemon = true) { socket.use { serve(it) } }
            }
        }
    }

    private fun serve(socket: Socket) {
        val reader = socket.getInputStream().bufferedReader(Charsets.ISO_8859_1)
        val requestLine = reader.readLine() ?: return
        val path = requestLine.split(" ")[1].trimStart('/')
        var range: String? = null
        while (true) {
            val line = reader.readLine() ?: break
            if (line.isEmpty()) break
            if (line.startsWith("Range:", ignoreCase = true)) range = line.substringAfter(":").trim()
        }
        val out = socket.getOutputStream()
        fun head(status: String, headers: List<String>) =
            out.write(("HTTP/1.1 $status\r\n" + headers.joinToString("") { "$it\r\n" } + "Connection: close\r\n\r\n").toByteArray())
        val body = files[path]
        if (body == null) {
            head("404 Not Found", listOf("Content-Length: 0")); return
        }
        rangesSeen += range
        var start = 0
        if (range != null && honourRange) {
            start = Regex("""bytes=(\d+)-""").find(range)!!.groupValues[1].toInt()
            if (start >= body.size) {
                head("416 Range Not Satisfiable", listOf("Content-Length: 0")); return
            }
            head("206 Partial Content", listOf("Content-Length: ${body.size - start}", "Content-Range: bytes $start-${body.size - 1}/${body.size}"))
        } else {
            head("200 OK", listOf("Content-Length: ${body.size}"))
        }
        val end = if (cutAfter in 1 until body.size - start) start + cutAfter else body.size
        runCatching { out.write(body, start, end - start); out.flush() }
    }

    @AfterTest
    fun tearDown() {
        server.close()
        dir.deleteRecursively()
    }

    private fun url(name: String) = "http://127.0.0.1:${server.localPort}/$name"

    private val connect: (String, Long) -> HttpURLConnection = { u, offset ->
        (URL(u).openConnection() as HttpURLConnection).apply {
            if (offset > 0) setRequestProperty("Range", "bytes=$offset-")
        }
    }

    private fun sha(b: ByteArray) = MessageDigest.getInstance("SHA-256").digest(b).joinToString("") { "%02x".format(it) }

    private fun spec(name: String, body: ByteArray, source: ModelSource = ModelSource.Url(url(name))) = ModelSpec(
        id = name, fileName = name, role = ModelRole.DETECTOR, source = source, sizeBytes = body.size.toLong(),
        sha256 = sha(body), licence = "test", origin = "test", required = true, description = "test",
    )

    @Test
    fun downloadsAndVerifies() {
        val body = Random(1).nextBytes(300_000)
        files["a.onnx"] = body
        ModelDownloader(dir, connect).install(listOf(spec("a.onnx", body)))
        assertContentEquals(body, File(dir, "a.onnx").readBytes())
        assertFalse(File(dir, "a.onnx.part").exists())
    }

    @Test
    fun resumesWithARangeRequest() {
        val body = Random(2).nextBytes(500_000)
        files["b.onnx"] = body
        File(dir, "b.onnx.part").writeBytes(body.copyOf(123_456)) // an earlier, interrupted download
        ModelDownloader(dir, connect).install(listOf(spec("b.onnx", body)))
        assertEquals("bytes=123456-", rangesSeen.single())
        assertContentEquals(body, File(dir, "b.onnx").readBytes())
    }

    @Test
    fun aCutConnectionLeavesAPartThatTheNextAttemptFinishes() {
        val body = Random(3).nextBytes(400_000)
        files["c.onnx"] = body
        val s = spec("c.onnx", body)
        cutAfter = 150_000
        assertFailsWith<Exception> { ModelDownloader(dir, connect).install(listOf(s)) }
        assertFalse(File(dir, "c.onnx").exists(), "an incomplete file must never get the final name")
        cutAfter = -1
        ModelDownloader(dir, connect).install(listOf(s))
        assertContentEquals(body, File(dir, "c.onnx").readBytes())
        assertTrue(rangesSeen.last()!!.startsWith("bytes="))
    }

    @Test
    fun restartsWhenTheServerIgnoresRange() {
        val body = Random(4).nextBytes(200_000)
        files["d.onnx"] = body
        File(dir, "d.onnx.part").writeBytes(body.copyOf(50_000))
        honourRange = false
        ModelDownloader(dir, connect).install(listOf(spec("d.onnx", body)))
        assertContentEquals(body, File(dir, "d.onnx").readBytes())
    }

    @Test
    fun rejectsAFileWithTheWrongChecksum() {
        val body = Random(5).nextBytes(100_000)
        files["e.onnx"] = body
        val wrong = spec("e.onnx", body).copy(sha256 = "0".repeat(64))
        assertFailsWith<IntegrityException> { ModelDownloader(dir, connect).install(listOf(wrong)) }
        assertFalse(File(dir, "e.onnx").exists())
        assertFalse(File(dir, "e.onnx.part").exists(), "a corrupt download is discarded, not resumed")
    }

    @Test
    fun unpacksModelsFromAnArchiveByCatalogName() {
        val det = Random(6).nextBytes(70_000)
        val rec = Random(7).nextBytes(90_000)
        val zipBytes = ByteArrayOutputStream().also { bos ->
            ZipOutputStream(bos).use { z ->
                z.putNextEntry(ZipEntry("buffalo/det.onnx")); z.write(det); z.closeEntry()
                z.putNextEntry(ZipEntry("../../evil/rec.onnx")); z.write(rec); z.closeEntry() // path tricks are ignored
            }
        }.toByteArray()
        files["pack.zip"] = zipBytes
        val archive = ArchiveSpec("pack", url("pack.zip"), zipBytes.size.toLong(), sha(zipBytes))
        val specs = listOf(
            spec("det.onnx", det, ModelSource.ZipEntry(archive, "det.onnx")),
            spec("rec.onnx", rec, ModelSource.ZipEntry(archive, "rec.onnx")),
        )
        val plan = ModelDownloader.plan(dir, specs) { null }
        assertEquals(1, plan.size, "one download for the whole archive")
        ModelDownloader(dir, connect).install(specs)
        assertContentEquals(det, File(dir, "det.onnx").readBytes())
        assertContentEquals(rec, File(dir, "rec.onnx").readBytes())
        assertFalse(File(dir, "pack.zip").exists(), "the archive is deleted after unpacking")
        assertFalse(File(dir.parentFile, "evil").exists())
    }

    @Test
    fun onlyHttpsIsAllowedForRealDownloads() {
        assertFailsWith<IllegalArgumentException> { ModelDownloader.openConnection("http://example.com/x.onnx", 0) }
    }
}
