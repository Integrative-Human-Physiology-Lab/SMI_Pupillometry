// JobRegistry.cs -- finds IIrisJob implementations by reflection (Plan 2, Task 1).
using System;
using System.Collections.Generic;
using System.Linq;

public static class JobRegistry
{
    static Dictionary<string, Type> kinds;

    public static IEnumerable<string> Kinds { get { Scan(); return kinds.Keys; } }

    static void Scan()
    {
        if (kinds != null) return;
        kinds = new Dictionary<string, Type>();
        foreach (var asm in AppDomain.CurrentDomain.GetAssemblies())
        {
            Type[] types;
            try { types = asm.GetTypes(); } catch (System.Reflection.ReflectionTypeLoadException e) { types = e.Types.Where(t => t != null).ToArray(); }
            foreach (var t in types)
            {
                if (t.IsAbstract || t.IsInterface || !typeof(IIrisJob).IsAssignableFrom(t) || t.GetConstructor(Type.EmptyTypes) == null) continue;
                var j = (IIrisJob)Activator.CreateInstance(t);
                kinds[j.Kind] = t;
            }
        }
    }

    // a NEW job instance of that kind, or null
    public static IIrisJob Get(string kind)
    {
        Scan();
        return kind != null && kinds.TryGetValue(kind, out var t) ? (IIrisJob)Activator.CreateInstance(t) : null;
    }
}
