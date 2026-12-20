// NpzWriter.cs -- numpy .npz (zip of .npy members, stored) writer and reader for the LUT job (Plan 2, Task 9).
// Arrays: float32 ('<f4') and bool ('|b1'), C order. Files are written atomically (tmp + replace).
using System;
using System.Collections.Generic;
using System.IO;
using System.IO.Compression;
using System.Text;

public static class NpzWriter
{
    public class Arr { public string descr; public int[] shape; public byte[] data; }

    public static Arr F32(float[] v, params int[] shape)
    {
        var b = new byte[v.Length * 4];
        Buffer.BlockCopy(v, 0, b, 0, b.Length);
        return new Arr { descr = "<f4", shape = shape, data = b };
    }

    public static Arr Bool(bool[] v, params int[] shape)
    {
        var b = new byte[v.Length];
        for (int i = 0; i < v.Length; i++) b[i] = v[i] ? (byte)1 : (byte)0;
        return new Arr { descr = "|b1", shape = shape, data = b };
    }

    static byte[] Npy(Arr a)
    {
        string shp = a.shape.Length == 1 ? $"({a.shape[0]},)" : "(" + string.Join(", ", a.shape) + ")";
        string h = "{'descr': '" + a.descr + "', 'fortran_order': False, 'shape': " + shp + ", }";
        int pre = 10, total = pre + h.Length + 1;
        int pad = (64 - total % 64) % 64;
        h = h + new string(' ', pad) + "\n";
        var ms = new MemoryStream();
        ms.Write(new byte[] { 0x93, (byte)'N', (byte)'U', (byte)'M', (byte)'P', (byte)'Y', 1, 0 }, 0, 8);
        ms.WriteByte((byte)(h.Length & 0xff)); ms.WriteByte((byte)(h.Length >> 8));
        var hb = Encoding.ASCII.GetBytes(h); ms.Write(hb, 0, hb.Length);
        ms.Write(a.data, 0, a.data.Length);
        return ms.ToArray();
    }

    // arrays (name -> Arr; written as name.npy) + text members (name -> text, e.g. "meta.json")
    public static void Write(string path, Dictionary<string, Arr> arrays, Dictionary<string, string> texts)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(path));
        var ms = new MemoryStream();
        using (var z = new ZipArchive(ms, ZipArchiveMode.Create, true))
        {
            foreach (var kv in arrays)
            {
                var e = z.CreateEntry(kv.Key + ".npy", CompressionLevel.NoCompression);
                using (var s = e.Open()) { var b = Npy(kv.Value); s.Write(b, 0, b.Length); }
            }
            foreach (var kv in texts)
            {
                var e = z.CreateEntry(kv.Key, CompressionLevel.NoCompression);
                using (var s = e.Open()) { var b = Encoding.UTF8.GetBytes(kv.Value); s.Write(b, 0, b.Length); }
            }
        }
        JobFiles.WriteAtomic(path, ms.ToArray());
    }

    // reader for our own files: name -> Arr (data without the header), texts -> string
    public static (Dictionary<string, Arr> arrays, Dictionary<string, string> texts) Read(string path)
    {
        var arrays = new Dictionary<string, Arr>(); var texts = new Dictionary<string, string>();
        using (var fs = File.OpenRead(path)) using (var z = new ZipArchive(fs, ZipArchiveMode.Read))
            foreach (var e in z.Entries)
            {
                byte[] b;
                using (var s = e.Open()) using (var m = new MemoryStream()) { s.CopyTo(m); b = m.ToArray(); }
                if (!e.Name.EndsWith(".npy")) { texts[e.Name] = Encoding.UTF8.GetString(b); continue; }
                int hl = b[8] | (b[9] << 8);
                string h = Encoding.ASCII.GetString(b, 10, hl);
                var a = new Arr { descr = h.Contains("<f4") ? "<f4" : "|b1" };
                int s0 = h.IndexOf("'shape': (") + 10, s1 = h.IndexOf(')', s0);
                var parts = h.Substring(s0, s1 - s0).Split(new[] { ',', ' ' }, StringSplitOptions.RemoveEmptyEntries);
                a.shape = Array.ConvertAll(parts, int.Parse);
                a.data = new byte[b.Length - 10 - hl];
                Buffer.BlockCopy(b, 10 + hl, a.data, 0, a.data.Length);
                arrays[e.Name.Substring(0, e.Name.Length - 4)] = a;
            }
        return (arrays, texts);
    }

    public static float[] ToF32(Arr a) { var v = new float[a.data.Length / 4]; Buffer.BlockCopy(a.data, 0, v, 0, a.data.Length); return v; }
    public static bool[] ToBool(Arr a) { var v = new bool[a.data.Length]; for (int i = 0; i < v.Length; i++) v[i] = a.data[i] != 0; return v; }
}
