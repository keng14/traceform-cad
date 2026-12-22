using System;
using System.Linq;
using System.Globalization;
using ACadSharp;
using ACadSharp.IO;
using ACadSharp.Entities;
using CSMath;
class Export {
 static void Main(string[] args){
  System.Threading.Thread.CurrentThread.CurrentCulture=CultureInfo.InvariantCulture;
  var doc=new CadDocument(ACadVersion.AC1027);
  double w=double.Parse(args[1]),h=double.Parse(args[2]);
  doc.Header.InsUnits=(ACadSharp.Types.Units.UnitsType)int.Parse(args[3]);
  doc.Header.ModelSpaceExtMin=new XYZ(0,0,0);
  doc.Header.ModelSpaceExtMax=new XYZ(w,h,0);
  foreach(var v in doc.VPorts){v.Center=new XY(w/2,h/2);v.ViewHeight=Math.Max(h,w)*1.1;}
  var labels=new ACadSharp.Tables.Layer("PDF-TEXT");
  doc.Layers.Add(labels);
  var geometry=new ACadSharp.Tables.Layer("LINEWORK");
  doc.Layers.Add(geometry);
  var grid=new ACadSharp.Tables.Layer("GRID");
  var dims=new ACadSharp.Tables.Layer("DIMENSIONS");
  var ocr=new ACadSharp.Tables.Layer("OCR-TEXT");
  var walls=new ACadSharp.Tables.Layer("STRAIGHT");
  doc.Layers.Add(grid);doc.Layers.Add(dims);doc.Layers.Add(ocr);doc.Layers.Add(walls);
  var style=doc.DimensionStyles.First();
  style.DecimalPlaces=(short)(args[3]=="4"?0:3);
  style.ScaleFactor=1;
  var names=new []{"A-WALL","A-DOOR","A-WINDOW","A-FURNITURE"};
  var colors=new short[]{7,30,4,3};
  var layers=names.Select((n,i)=>new ACadSharp.Tables.Layer(n){Color=new Color(colors[i])}).ToArray();
  foreach(var l in layers)doc.Layers.Add(l);
  var dashed=new ACadSharp.Tables.LineType("DASHED"){Description="Dashed"};
  dashed.AddSegment(new ACadSharp.Tables.LineType.Segment(){Length=2});
  dashed.AddSegment(new ACadSharp.Tables.LineType.Segment(){Length=-1});
  doc.LineTypes.Add(dashed);
  var palette=new string[]{"","RED","YELLOW","GREEN","CYAN","BLUE","MAGENTA"};
  var groups=new System.Collections.Generic.Dictionary<string,ACadSharp.Tables.Layer>();
  Func<ACadSharp.Tables.Layer,int,ACadSharp.Tables.Layer> tint=(source,code)=>{
   if(code<1 || code>6)return source;
   string name=(source.Name.StartsWith("A-")?source.Name:"COLOR")+"-"+palette[code];
   if(!groups.ContainsKey(name)){
    groups[name]=new ACadSharp.Tables.Layer(name){Color=new Color((short)code)};
    doc.Layers.Add(groups[name]);
   }
   return groups[name];
  };
  var fillLayer=new ACadSharp.Tables.Layer("A-WALL-HATCH"){Color=new Color((short)8)};
  int references=0, fills=0;
  string s;
  while((s=Console.ReadLine())!=null){
   int shade=0;
   if(s.StartsWith("@")){shade=int.Parse(s.Substring(1,1));s=s.Substring(3);}
   if(s.StartsWith("F ")){
    if(fills++==0)doc.Layers.Add(fillLayer);
    var fill=new Hatch(){IsSolid=true,Pattern=HatchPattern.Solid,PatternType=HatchPatternType.SolidFill,Style=HatchStyleType.Normal,Layer=fillLayer};
    int loops=int.Parse(s.Substring(2));
    for(int k=0;k<loops;k++){
     var points=Console.ReadLine().Split(' ').Select(double.Parse).ToArray();
     var ring=new Hatch.BoundaryPath();
     if(k==0)ring.Flags|= (ACadSharp.Entities.BoundaryPathFlags)1;
     for(int i=0;i<points.Length;i+=2){
      int next=(i+2)%points.Length;
      ring.Edges.Add(new Hatch.BoundaryPath.Line(){Start=new XY(points[i],points[i+1]),End=new XY(points[next],points[next+1])});
     }
     fill.Paths.Add(ring);
    }
    doc.Entities.Add(fill);
    continue;
   }
   if(s.StartsWith("B ")){
    var argsB=s.Split(' ');
    int cat=int.Parse(argsB[1]),cnt=int.Parse(argsB[4]);
    var origin=new XYZ(double.Parse(argsB[2]),double.Parse(argsB[3]),0);
    var item=cat==3 && argsB.Length>5 ? "-"+argsB[5] : "";
    var record=new ACadSharp.Tables.BlockRecord(names[cat]+item+"-"+(++references).ToString("D4"));
    doc.BlockRecords.Add(record);
    for(int j=0;j<cnt;j++){
     string raw=Console.ReadLine();
     var data=raw.Substring(2).Split(' ').Select(v=>double.Parse(v)).ToArray();
     if(raw.StartsWith("R ")){record.Entities.Add(new Circle(){Center=new XYZ(data[0],data[1],0),Radius=data[2]});continue;}
     if(raw.StartsWith("A ")){
      var center=new XYZ(data[0],data[1],0);
      record.Entities.Add(new Arc(center,data[2],data[3],data[4]));
      continue;
     }
     var vertices=Enumerable.Range(0,data.Length/2).Select(i=>(IVector)new XY(data[i*2],data[2*i+1])).ToList();
     if(vertices.Count==2)record.Entities.Add(new Line(vertices[0],vertices[1]));
     else{
      bool ring=vertices.Count>3 && vertices.First().Equals(vertices.Last());
      if(ring)vertices.RemoveAt(vertices.Count-1);
      record.Entities.Add(new LwPolyline(vertices){IsClosed=ring});
     }
    }
    doc.Entities.Add(new Insert(record){InsertPoint=origin,Layer=tint(layers[cat],shade)});
    continue;
   }
   if(s.StartsWith("D ")){
    var n=s.Substring(2).Split(' ').Select(v=>double.Parse(v)).ToArray();
    var start=new XYZ(n[0],n[1],0);
    var end=new XYZ(n[2],n[3],0);
    if(start.Y>end.Y){var tmp=end;end=start;start=tmp;}
    bool vertical=start.X==end.X;
    var shift=vertical?new XYZ(n[4]*.6,0,0):new XYZ(0,-n[4]*.6,0);
    var d=new DimensionAligned(start+shift,end+shift);
    style.TextHeight=n[4];
    style.ArrowSize=n[4]*.65;
    style.DimensionLineGap=n[4]*.82;
    style.ExtensionLineExtension=n[4]*.36;
    style.ExtensionLineOffset=0;
    d.Style=style;d.Layer=dims;
    d.Offset=n[4]*.6;
    doc.Entities.Add(d);d.UpdateBlock();
    if(vertical)foreach(var mt in d.Block.Entities.OfType<MText>())mt.AlignmentPoint=new XYZ(0,1,0);
    continue;
   }
   var layer=geometry;
   if(s.StartsWith("G ")){layer=grid;s=s.Substring(2);}
   if(s.StartsWith("S ")){layer=walls;s=s.Substring(2);}
   if(s.StartsWith("O ")){layer=ocr;s=s.Substring(2);}
   layer=tint(layer,shade);
   if(s.StartsWith("R ")||s.StartsWith("A ")||s.StartsWith("H ")){
    var f0=s.Substring(2).Split(' ').Select(v=>double.Parse(v)).ToArray();
    var ctr=new XYZ(f0[0],f0[1],0);
    if(s.StartsWith("R "))doc.Entities.Add(new Circle(){Center=ctr,Radius=f0[2],Layer=layer});
    else if(s.StartsWith("A "))doc.Entities.Add(new Arc(ctr,f0[2],f0[3],f0[4]){Layer=layer});
    else doc.Entities.Add(new Line(ctr,new XYZ(f0[2],f0[3],0)){Layer=layer,LineType=dashed,LineTypeScale=f0[4]});
    continue;
   }
   if(s.StartsWith("C " )){var c=s.Split(' ');doc.Entities.Add(new Circle(){Center=new XYZ(double.Parse(c[1]),double.Parse(c[2]),0),Radius=double.Parse(c[3]),Layer=grid});continue;}
   if(s.StartsWith("T ")){
    var f=s.Split(' ');
    var t=new TextEntity();
    t.Value=System.Text.Encoding.UTF8.GetString(Convert.FromBase64String(f[6]));
    t.InsertPoint=new XYZ(double.Parse(f[1]),double.Parse(f[2]),0);
    t.Height=double.Parse(f[3]); t.Rotation=double.Parse(f[4]);
    t.WidthFactor=Math.Max(.3,Math.Min(2,double.Parse(f[5])/(t.Height*.85*t.Value.Length)));
    t.Layer=layer==geometry?labels:layer;doc.Entities.Add(t);continue;
   }
   var a=s.Split(' ').Select(x=>double.Parse(x)).ToArray();
   var pts=Enumerable.Range(0,a.Length/2).Select(i=>(IVector)new XY(a[2*i],a[2*i+1])).ToList();
   if(pts.Count==2)doc.Entities.Add(new Line(pts[0],pts[1]){Layer=layer});
   else {
    bool closed=pts.Count>3 && pts.First().Equals(pts.Last());
    if(closed)pts.RemoveAt(pts.Count-1);
    doc.Entities.Add(new LwPolyline(pts){Layer=layer,IsClosed=closed});
   }
  }
  bool dwg=args[0].EndsWith(".dwg");
  if(dwg) DwgWriter.Write(args[0],doc); else DxfWriter.Write(args[0],doc,false);
  var check=dwg?DwgReader.Read(args[0]):DxfReader.Read(args[0]);
  if(check.Entities.Count()!=doc.Entities.Count())throw new Exception("Verification failed");
  foreach(var dim in check.Entities.OfType<DimensionAligned>()){
   if(dim.Measurement<=0 || dim.Block==null || !dim.Block.Entities.Any())throw new Exception("Empty dimension");
  }
  if(check.Entities.OfType<Hatch>().Count(a=>a.IsSolid && a.Paths.Count>0 && a.Paths.All(p=>p.Edges.Count>=3))!=fills)throw new Exception("Hatch verification failed");
  var restored=check.Entities.OfType<Insert>().ToArray();
  if(restored.Length!=references || restored.Any(i=>i.Block==null || !i.Block.Entities.Any()))
   throw new Exception("Block verification failed");
  Console.WriteLine(check.Entities.Count()+" entities / "+references+" blocks");
 }
}

