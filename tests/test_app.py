import unittest

from streamlit.testing.v1 import AppTest


class DetectorTests(unittest.TestCase):
    def setUp(self):
        self.app = AppTest.from_file("../app.py", default_timeout=20).run()

    def test_all_classifiers_predict_from_pasted_text(self):
        self.app.text_area[0].set_value(
            "I walked across campus yesterday and finished my homework at the library."
        )
        for name in ("SVM", "Decision Tree", "AdaBoost"):
            with self.subTest(model=name):
                self.app.selectbox[0].select(name)
                self.app.button[0].click().run()
                self.assertFalse(self.app.exception)
                self.assertFalse(self.app.error)
                labels = [item.value for item in self.app.markdown]
                self.assertTrue({"Human-written", "AI-written"}.intersection(labels))
                self.assertFalse(any("Debug:" in label for label in labels))

    def test_empty_and_unusable_input_can_be_replaced(self):
        self.app.button[0].click().run()
        self.assertIn("Paste text", self.app.info[0].value)

        self.app.text_area[0].set_value("123 !!!").run()
        self.app.button[0].click().run()
        self.assertIn("longer sample", self.app.info[0].value)

        self.app.text_area[0].set_value("Campus buses arrived early this morning.").run()
        self.app.button[0].click().run()
        self.assertFalse(self.app.error)
        self.assertEqual(self.app.subheader[0].value, "Prediction")

    def test_invalid_upload_can_be_replaced(self):
        self.app.file_uploader[0].upload("broken.pdf", b"not a PDF")
        self.app.button[0].click().run()
        self.assertEqual(
            self.app.error[0].value,
            "Could not read the document. Try another file or paste the text.",
        )

        self.app.file_uploader[0].clear().upload(
            "sample.txt", b"Campus buses arrived early this morning.", "text/plain"
        )
        self.app.button[0].click().run()
        self.assertFalse(self.app.exception)
        self.assertFalse(self.app.error)
        self.assertEqual(self.app.subheader[0].value, "Prediction")
