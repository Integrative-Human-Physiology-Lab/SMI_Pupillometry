// SectionLabels.cs -- data holder on the "SectionView" object (IrisStudy/Section view): the dimension labels drawn in
// the Scene view (SectionLabelsDrawer draws them with Handles, crisp at any zoom) and the renderers hidden while the
// section is shown (restored by Section view/Off, also after a domain reload).
using System.Collections.Generic;
using UnityEngine;

public class SectionLabels : MonoBehaviour
{
    public List<Vector3> pos = new List<Vector3>();      // local (Eye frame, mm)
    public List<string> text = new List<string>();
    public List<Color> color = new List<Color>();
    public List<Renderer> hidden = new List<Renderer>();
    public string state = ""; public float planeX, offset;
    public void Add(Vector3 p, string t, Color c) { pos.Add(p); text.Add(t); color.Add(c); }
}
