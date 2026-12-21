import io, json, tempfile, unittest, zipfile
from pathlib import Path
from unittest.mock import patch
from PIL import Image
from inference import Store, scores, preview, ArtifactError, CLASSES
import app as web

def png():
    b=io.BytesIO()
    Image.new("RGB",(32,48),"gray").save(b,format="PNG")
    return b.getvalue()

class TestApp(unittest.TestCase):
    def test_archive_metadata(self):
        with tempfile.TemporaryDirectory() as d:
            meta={"project":"brain_tumor","task":"multiclass","classes":CLASSES["multiclass"],"input_shape":[1,224,224,3],"input_dtype":"float32","input_range":[0,255]}
            with zipfile.ZipFile(Path(d)/"brain_tumor_outputs.zip","w") as z:
                z.writestr("multiclass/metadata.json",json.dumps(meta))
                z.writestr("multiclass/class_names.json",json.dumps(CLASSES["multiclass"]))
                z.writestr("multiclass/model.keras",b"test-only-placeholder")
            store=Store(d)
            self.assertEqual(store.metadata("multiclass")["classes"],CLASSES["multiclass"])
            self.assertTrue(store.status("multiclass")[0])
            self.assertFalse(store.status("binary")[0])

    def test_class_mapping(self):
        self.assertEqual(max(scores([[.1,.2,.6,.1]],"multiclass"),key=lambda s:s["score"])["key"],"meningioma")
        self.assertAlmostEqual(scores([[.9]],"binary")[0]["score"],10)
        with self.assertRaises(ArtifactError):
            scores([[.9,.9,.8,.1]],"multiclass")

    def test_preview(self):
        self.assertTrue(preview(png()).startswith(b"\x89PNG"))
        with self.assertRaises(Exception):
            preview(b"not an image")

    def test_missing_models(self):
        with web.app.test_client() as c:
            response=c.get("/")
            self.assertEqual(response.status_code,200)
            self.assertIn(b"86.38",response.data)
            self.assertIn(b"Model archive required",response.data)
            self.assertEqual(c.get("/plots/binary/../not_allowed").status_code,404)
            self.assertIn(b"Select an MRI",c.post("/",data={}).data)
            self.assertIn(b"Analysis could not",c.post("/",data={"image":(io.BytesIO(b"garbage"),"bad.png")}).data)

    def test_result_rendering_mock_only(self):
        binary=scores([[.9]],"binary")
        multi=scores([[.1,.2,.6,.1]],"multiclass")
        prediction={"binary":{"scores":binary,"top":binary[1],"backend":"model.keras"},"multiclass":{"scores":multi,"top":multi[2],"backend":"model.keras"}}
        with patch.object(web.engine,"predict",return_value=(prediction,{},png(),None)):
            with web.app.test_client() as c:
                r=c.post("/",data={"image":(io.BytesIO(png()),"test.png")},content_type="multipart/form-data")
                self.assertEqual(r.status_code,200)
                self.assertIn(b"Meningioma",r.data)
                self.assertIn(b"60.0%",r.data)
                self.assertIn(b"Grad-CAM",r.data)
                self.assertIn(b"data:image/png;base64",r.data)

if __name__=="__main__":
    unittest.main()
