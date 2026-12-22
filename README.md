# Traceform CAD

Offline PDF and image to DWG/DXF converter with editable floor plans, wall hatching, door and window detection, OCR, and a Thai/English web interface.

Traceform แปลงแปลน PDF หรือภาพสแกนเป็น DWG และ DXF บนพีซี รองรับเมนูภาษาไทยและอังกฤษ ใช้งานผ่านเบราว์เซอร์บนคอมพิวเตอร์ แท็บเล็ต และมือถือ

## Run from source

Use a Windows x64 host with Python 3.12 x64, the Python launcher (`py`), .NET Framework 4.8 and a modern browser. The first setup downloads the Python wheels, OCR models and CAD libraries. Subsequent conversions run locally without internet access.

1. Clone or extract the repository.
2. Open PowerShell in this directory and run `.\setup.ps1`. This creates a local environment, installs pinned packages into `lib`, builds the C# exporter and runs the smoke test.
3. Double-click **Traceform.cmd**. Keep the terminal open during use. Close it to stop the server.

For the prebuilt local Windows package, extract the entire ZIP and run **Traceform.cmd** directly. The source repository excludes the runtime and third-party binaries.

## Quick start

1. Select Thai or English, follow the short introduction and open a PDF or image. A synthetic sample plan is included.
2. Use Overlay to compare the result. Review OCR text, wall joins and door swings. Click a block to change its layer or restore its traced geometry.
3. Calibrate with a known distance. Verify another span and choose units before exporting. A cropped screenshot generally has no reliable real-world scale.
4. Enable **Solid wall hatch** to preview and export solid HATCH entities on **A-WALL-HATCH**. Use CAD block recognition, corner joining and continuous double walls for complete wall boundaries. Open single lines cannot be filled. Hatch is a separate non-associative entity. Update it after editing wall geometry in CAD.
5. Download a single DWG or DXF, or convert all pages to ZIP. Batch mode uses per-page scale estimates and excludes manual preview edits.

## วิธีใช้

ติดตั้งครั้งแรกด้วย PowerShell โดยรัน `.\setup.ps1` ในโฟลเดอร์โปรเจกต์ จากนั้นเปิด **Traceform.cmd** เลือกภาษาและไฟล์ ตรวจแนวผนัง ประตู หน้าต่าง และข้อความในโหมดซ้อนภาพ ตั้งมาตราส่วนจากระยะที่ทราบ เปิดหรือปิด **เติมผนังทึบ (Hatch)** แล้วดาวน์โหลดแบบ

## Phone and tablet

Run **Traceform-WiFi.cmd** on the PC, then scan its QR code on the same trusted private network. The PC must stay running. The mobile browser sends drawings to the PC over unencrypted local HTTP. Anyone with the session link can use the converter and modify shared OCR examples. Keep the link private. Do not expose this server to the internet. Windows Firewall and network isolation may restrict access.

ใช้มือถือหรือแท็บเล็ตใน Wi-Fi ส่วนตัวเดียวกัน เปิด **Traceform-WiFi.cmd** บนพีซีแล้วสแกน QR Code ปิดหน้าต่างคำสั่งเมื่อใช้เสร็จ การรับส่งในเครือข่ายใช้ HTTP ที่ไม่เข้ารหัส

## Implementation and limits

- Python, OpenCV, PyMuPDF and Shapely process vectors, scans and connected wall faces. Local ONNX models handle scanned text. The interface language does not determine OCR coverage.
- Repeated masonry piers and parallel glazing rails provide window candidates. Door detection uses straight leaves and supporting swing arcs. Unusual symbols, sliding doors, furniture and low-resolution scans can cause missed or false detections.
- Editable CAD geometry uses ACadSharp and a C# exporter. Drawings are reopened after writing. Verify the result in the intended CAD software before relying on dimensions or quantities.
- Local OCR training examples are stored in `font-examples.json`. Clear them from the app. Keep project drawings, private data and credentials out of source control.

## Tests

After setup, run these commands from the project root.

```powershell
.\runtime\Scripts\python.exe tests\smoke.py
.\runtime\Scripts\python.exe tests\walls.py
```

The smoke test loads the local OCR models and exports the bundled PDF with hatch enabled and disabled while blocking Python socket connections. The geometry tests cover L, T and X connections, duplicate walls and openings.

## Third-party components

See `requirements.txt`, `setup.ps1` and the notices in `cad/`. Review each dependency's redistribution terms, including PyMuPDF and the OCR model files, before publishing a binary release. No license for this project's original code has been selected yet.

## Furniture inspection

Enable **Separate furniture & fixtures** with block recognition. The category counts below the drawing are buttons. Select a category to zoom to a piece, step through similar items with the arrows, or select Compare to overlay the source. Correct the category if needed. Done restores the previous view. Each recognized item has a separate editable block definition on A-FURNITURE. The block name includes the category and a unique number.

เปิด **แยกเฟอร์นิเจอร์และสุขภัณฑ์รายชิ้น** แล้วแตะประเภทใต้ภาพเพื่อซูม เลื่อนดูทีละชิ้นด้วยลูกศร กดเทียบต้นฉบับเพื่อดูเส้นซ้อนภาพ และเลือกประเภทใหม่ได้ก่อนดาวน์โหลด

Detection uses local geometry and room labels. Overlapping symbols, rotated items, faint strokes and unreadable room names can leave partial geometry or grouped objects. Review the overlay before editing or measuring.

## Faint line recovery

For scanned centerline drawings, enable **Recover faint furniture lines** together with **Separate furniture & fixtures**. The converter samples the pre-OCR image and connects aligned fragments within the detected furniture bounds. Select a piece and use Compare, then clear Keep repairs to omit its added segments. This only affects single-page export. Geometry fully hidden by labels remains uncertain. Run tests/repairs.py for synthetic faint-line, blank-gap and occlusion checks.

## Matching repeated furniture

Enable **Repair from matching furniture** under Automatic cleanup. Within one sheet the converter compares measured outlines of the same category, aligns similar copies by size and orientation and transfers supported missing spans between open ends. Original points and block origins stay fixed. These additions are estimates. Check each matched piece in Compare and uncheck Use matching pieces to exclude its inferred strokes from a single download. Outline mode skips this step. Run tests/matching.py for rotation, scale, reversed curves and rejection cases.

เปิด **เติมเส้นจากชิ้นที่เหมือนกัน** เพื่อเปรียบเทียบเฟอร์นิเจอร์ในหน้าเดียวกัน เลือกชิ้นงานแล้วกดเทียบต้นฉบับ ยกเลิก **ใช้เส้นจากชิ้นต้นแบบ** เพื่อปิดเฉพาะเส้นที่อนุมานในชิ้นนั้น

## Choose a master and learn from examples

Select a furniture block, check its type, then choose **Use as template & repair page**. Review each candidate with Review next. Undo last repair restores the previous repair set. This action affects the current preview and single-page download only. The chosen geometry is matched against already recognized blocks of the same type. It does not replace whole symbols.

**Save for future plans** stores normalized original linework and category in furniture-examples.json in the Windows user profile. The library supports 120 distinct examples. The nearest-example matcher compares outlines in local coordinates, aligns orientations and checks open endpoints before adding missing strokes. Approved matches have priority over automatic matching. New scans and batches use these examples if Use saved furniture templates is enabled. Clear templates removes all saved examples. No neural network is retrained. Furniture geometry can be sensitive. Operators who have the Wi-Fi link can change this shared library.

เลือกบล็อกที่สมบูรณ์ ตรวจประเภท แล้วกด **ใช้เป็นต้นแบบซ่อมทั้งหน้า** กดตรวจชิ้นถัดไปเพื่อเทียบเส้น หรือย้อนการซ่อมล่าสุด หากต้องการใช้ซ้ำให้กด **บันทึกไว้ใช้กับแปลนถัดไป** ระบบจำเฉพาะเส้นต้นฉบับของชิ้นที่เลือก ล้างคลังได้จากเมนูปรับแบบอัตโนมัติ

Open **Saved templates** to preview each normalized drawing, repair the current page using a specific example or remove a single example. Removing an example affects future matching. Use Undo last repair to revert a manual change on the current page.

กด **ต้นแบบที่บันทึก** เพื่อดูรูปแต่ละชิ้น เลือกซ่อมหน้านี้ หรือลบเฉพาะตัวอย่างที่ไม่ต้องการ

## Offline learning from corrections

Select a recognized furniture block. Changing its category or enabling/disabling a repair records an explicit decision. Confirm correct approves the visible geometry. Reject added lines disables the currently active repair sources for matching examples. Not furniture returns that block to linework. Undo last lesson removes the newest learning event, not the current drawing edit. Clear removes all feedback. Changes to memory apply on the next conversion. Use Learn from edits offline to pause both learning and reuse in the current session.

Examples are shape signatures, categories, repair decisions and confirmed local geometry in furniture-feedback.sqlite3 on the host. The original page, label strings and insertion coordinates are not part of this database. Similar pieces share decisions, exact signatures take priority, and later feedback supersedes earlier decisions for the same attribute. Only recognized furniture is eligible. The model does not learn new object detectors from scratch. Manual templates and OCR samples have separate controls. Wi-Fi users share the PC's feedback database and can change it. Do not publish the database.

เปิดเรียนรู้จากการแก้ไขแบบออฟไลน์ แล้วเลือกชิ้นงาน เปลี่ยนประเภทหรือเลือกเส้นซ่อมเพื่อให้ระบบจำ กดยืนยันเมื่อเส้นถูกต้อง ถ้าเส้นเติมผิดให้กดเส้นที่เติมผิด เลือกไม่ใช่เฟอร์นิเจอร์เพื่อคืนเป็นเส้นเดิม ย้อนการเรียนรู้ล่าสุดหรือล้างประวัติได้ ผลมีผลในการแปลงครั้งถัดไป ข้อมูลใช้ร่วมกันบนพีซีเครื่องเดียวกัน

## Portable learning backups

On the host PC open **Learning backups** to export a versioned .traceform.json file. Import it on a new installation before starting the next conversion. Merge preserves conflicting local settings. Replace restores the complete snapshot after saving the current data. Review counts before confirming. Automatic copies are stored in the Windows user profile under AppData/Local/Traceform/Backups. The newest 20 are retained. Clearing active examples does not erase those backups. Backups are unencrypted. Copy a separate export to another drive before replacing a PC or deleting a directory. See Quick-start.txt for Thai and English instructions. Run tests/backup_test.py for an isolated migration and corruption test.


## Updates and removable storage

On the host PC open Learning backups and choose an existing folder in Windows. A profile-specific subfolder mirrors the 20 latest local copies. Leave OneDrive running for cloud uploads. The app checks the original folder marker and retries every 30 seconds while running. Disconnect retains existing files.

The same Windows account reuses AppData/Local/Traceform across releases. Missing stores recover from the latest valid local snapshot, then the configured mirror if available. First launch also looks for legacy data in the app folder or the old sibling Traceform-Backups folder. Import a previous export if the old files are elsewhere. Close the old server before updating. Run tests/profile_test.py to simulate upgrades and drive changes.

## Multi-PC sync / ซิงค์ระหว่าง PC

Open Backup on each PC and choose the same trusted shared folder under Sync across PCs.
เลือกโฟลเดอร์ร่วมเดียวกันในทุกเครื่อง เช่น OneDrive ที่ตั้งให้เก็บไว้ในอุปกรณ์นี้เสมอ หรือโฟลเดอร์เครือข่ายที่เขียนได้
Traceform-Sync contains one unencrypted snapshot per Windows profile with feedback, master geometry and OCR examples. Use separate profile IDs. OneDrive handles transport. Folder status only confirms local access.
The app checks on startup, after edits and every 30 seconds while running. Keep the app open after reconnecting.
Matching records are merged by content and occurrence count. Divergent answers are retained with local preference. Re-teach after merging to resolve a disagreement.
Sync is additive. Undo, deletion and replacement can be reversed by a shared copy. Disconnect before clearing data. Disconnect leaves shared files intact.
Limits per combined snapshot are 5000 templates and 64 MiB. Keep independent exports. Avoid sharing with untrusted writers.
