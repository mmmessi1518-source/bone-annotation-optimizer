import base64
from copy import deepcopy
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'vendor')]
import numpy as np
from PIL import Image, ImageDraw

from bone_optimizer.annotation_io import Annotation, load_annotation, region_from_shapes, write_new_json
from bone_optimizer.core import prepare, optimize
from bone_optimizer.vectorize import editable_polygons, make_shape, export_document
from bone_optimizer.service import process_file, plan_files, load_training_mask, save_training_mask
from bone_optimizer.annotation_io import COLORS


def box(label, x0, y0, x1, y1):
    return make_shape(label, [[x0,y0],[x1,y0],[x1,y1],[x0,y1]])


def annotation(shapes, size=(64,48)):
    document = {'version':'6.3.1','shapes':shapes,'imageWidth':size[0],'imageHeight':size[1],
                'imagePath':'photo.png','imageData':None,'flags':{}}
    return Annotation(Path('test.json'), document, None, Image.new('RGB',size), 'test', [])


class LogicTests(unittest.TestCase):
    def test_editable_contours_compact_exact_staircase(self):
        image = Image.new('1', (1100, 420))
        ImageDraw.Draw(image).polygon([(8, 11), (1080, 301), (1081, 398), (18, 117), (3, 49)],
                                      fill=1, outline=1)
        pixels = np.asarray(image)
        polygons = editable_polygons(pixels)
        self.assertEqual(len(polygons), 1)
        self.assertLess(len(polygons[0]), 550)
        self.assertTrue(np.array_equal(pixels, region_from_shapes(
            [make_shape('bone', p) for p in polygons], image.size)))

    def test_short_seams_preserve_holes_and_avoid_cutting_other_components(self):
        pixels = np.zeros((100, 160), dtype=bool)
        pixels[15:85, 20:140] = True
        for x in (34, 65, 94):
            pixels[35:51, x:x+10] = False
        pixels[3:9, 25:124] = True
        polygons = editable_polygons(pixels)
        self.assertEqual(len(polygons), 3)
        self.assertTrue(np.array_equal(pixels, region_from_shapes(
            [make_shape('none_bone', p) for p in polygons], (160, 100))))

    def test_thin_inferred_strip_attached_to_main_bone_is_ignored(self):
        source = annotation([box('specimen', 2, 2, 55, 40), box('none_bone', 2, 5, 45, 40)])
        prepared = prepare(source)
        old = optimize(prepared, 1, thin_gap_width=0)
        narrow = optimize(prepared, 1, thin_gap_width=2)
        cleaned = optimize(prepared, 1, thin_gap_width=3)
        self.assertEqual(old.mask[3, 20], 1)
        self.assertEqual(narrow.mask[3, 20], 1)
        self.assertTrue(np.all(cleaned.mask[2:5, 20:40] == 255))
        self.assertTrue(np.all(cleaned.mask[10:35, 48:54] == 1))
        self.assertEqual(cleaned.mask[1, 20], 0)
        self.assertEqual(cleaned.mask[5, 20], 2)
        self.assertEqual(cleaned.report['small_regions_to_ignore']['bone']['pixels'], 0)
        self.assertGreater(cleaned.report['thin_gaps_to_ignore']['pixels'], 0)
        self.assertTrue(np.array_equal(old.mask, optimize(prepared, 1, thin_gap_width=0).mask))

    def test_thin_gap_rule_preserves_explicit_tissue_and_reopened_result(self):
        specimen = box('specimen', 2, 2, 55, 40)
        nonbone = box('none_bone', 2, 5, 45, 40)
        explicit_bone = box('bone', 2, 2, 55, 4)
        explicit = optimize(prepare(annotation([specimen, nonbone, explicit_bone])), 0)
        self.assertEqual(explicit.mask[3, 20], 1)
        self.assertEqual(explicit.report['thin_gaps_to_ignore']['pixels'], 0)
        inferred = optimize(prepare(annotation([specimen, nonbone])), 0)
        document, _ = export_document(inferred, Path('out.json'), layout='independent')
        reopened = annotation(document['shapes'])
        self.assertTrue(np.array_equal(optimize(prepare(reopened), 0).mask, inferred.mask))

    def test_layered_training_has_one_background_and_preserves_nested_holes(self):
        from bone_optimizer.annotation_io import render_ordered
        shapes = [box('specimen', 3, 2, 61, 44), box('bone', 10, 8, 51, 37),
                  box('ignore', 16, 12, 19, 16), box('ignore', 27, 19, 31, 24)]
        a = annotation(shapes)
        reference = optimize(prepare(a), 0, thin_gap_width=0)
        document, report = export_document(reference, Path('out.json'))
        self.assertEqual(report['vertices_by_label']['background'], 4)
        self.assertLessEqual(report['output_vertices'], 20)
        self.assertTrue(np.array_equal(render_ordered(document['shapes'], a.size), reference.mask))
        a.document = document
        changed = box('background', 20, 26, 24, 29)
        a.document['shapes'].append(changed)
        expected = reference.mask.copy()
        expected[26:30, 20:25] = 0
        reopened = optimize(prepare(a), 0)
        self.assertTrue(np.array_equal(reopened.mask, expected))
        for layout in ('layered', 'independent'):
            converted, _ = export_document(reopened, Path('out.json'), layout=layout)
            check = annotation(converted['shapes'])
            check.document = converted
            self.assertTrue(np.array_equal(optimize(prepare(check), 0).mask, expected))
        a.document['shapes'] = a.document['shapes'][:1]
        self.assertFalse(optimize(prepare(a), 0).mask.any())

    def test_layered_export_interlocking_classes_and_multiple_specimens(self):
        from bone_optimizer.annotation_io import NAMES, render_ordered
        rng = np.random.default_rng(832)
        for _ in range(5):
            a = annotation([box('specimen', 0, 0, 63, 47), box('bone', 3, 3, 30, 30)])
            result = optimize(prepare(a), 0)
            result.mask[:] = rng.choice(list(NAMES), result.mask.shape)
            result.prepared.specimen = result.mask != 0
            doc, _ = export_document(result, Path('out.json'))
            self.assertTrue(np.array_equal(render_ordered(doc['shapes'], a.size), result.mask))

    def test_cli_help_on_english_windows_encoding(self):
        environment = {**os.environ, 'PYTHONIOENCODING': 'cp1252'}
        completed = subprocess.run([sys.executable, '-s', str(ROOT/'start.py'), '--cli', '--help'],
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=environment)
        self.assertEqual(completed.returncode, 0, completed.stderr.decode('utf-8',errors='replace'))
        self.assertIn('骨样标注优化',completed.stdout.decode('utf-8'))

    def test_infer_both_directions_and_clip(self):
        for label, value, inferred in [('bone',1,2),('none_bone',2,1)]:
            a = annotation([box('specimen',10,10,50,35),box(label,0,0,20,20),box('ignore',45,30,55,40)])
            result = optimize(prepare(a),0)
            self.assertEqual(result.mask[12,12],value)
            self.assertEqual(result.mask[25,30],inferred)
            self.assertEqual(result.mask[33,48],255)
            self.assertEqual(result.mask[40,55],0)

    def test_explicit_gaps_and_overlap(self):
        a = annotation([box('specimen',0,0,60,40),box('bone',5,5,30,30),box('none_bone',20,10,40,35)])
        result = optimize(prepare(a),0)
        self.assertEqual(result.mask[15,25],255)
        self.assertEqual(result.mask[1,1],255)
        self.assertEqual(result.mask[8,8],1)
        self.assertEqual(result.mask[33,35],2)

    def test_threshold_reversible_equal_and_eight_connected(self):
        a = annotation([box('specimen',0,0,63,47),box('bone',5,5,7,7),box('bone',8,8,8,8),box('bone',25,20,45,40)])
        p = prepare(a)
        low = optimize(p,9)
        high = optimize(p,10)
        self.assertEqual(low.mask[5,5],1)
        self.assertEqual(high.mask[5,5],255)
        self.assertTrue(np.array_equal(low.mask,optimize(p,9).mask))
        self.assertEqual(optimize(p,0).mask[5,5],1)

    def test_invalid_mode_unknown_label_background(self):
        shapes = [box('specimen',0,0,50,40),box('bone',0,0,10,10)]
        with self.assertRaises(ValueError): prepare(annotation(shapes),'none_bone')
        with self.assertRaises(ValueError): prepare(annotation(shapes+[box('other',0,0,1,1)]))
        with self.assertRaises(ValueError): prepare(annotation(shapes+[box('background',2,2,3,3)]))
        with self.assertRaises(ValueError): prepare(annotation([]))

    def test_selected_subtraction_accepts_matching_existing_complement(self):
        for selected, complementary in [('bone', 'none_bone'), ('none_bone', 'bone')]:
            specimen = box('specimen', 2, 2, 50, 40)
            source = box(selected, 10, 10, 25, 25)
            first = optimize(prepare(annotation([specimen, source])), 0)
            complement_value = 1 if complementary == 'bone' else 2
            counterpart = [make_shape(complementary, p)
                           for p in editable_polygons(first.mask == complement_value)]
            for shape in counterpart:
                shape['generated_by'] = 'specimen-mask-converter'
            prepared = prepare(annotation([specimen, source, *counterpart]), selected)
            second = optimize(prepared, 0)
            self.assertTrue(np.array_equal(first.mask, second.mask))
            self.assertTrue(second.report['checked_existing_complement'])

    def test_selected_subtraction_rejects_changed_existing_complement(self):
        specimen = box('specimen', 2, 2, 50, 40)
        source = box('none_bone', 10, 10, 25, 25)
        baseline = optimize(prepare(annotation([specimen, source])), 0)
        counterpart = [make_shape('bone', p) for p in editable_polygons(baseline.mask == 1)]
        counterpart[0]['points'][0][0] += 3  # Simulate a later Labelme vertex edit.
        with self.assertRaisesRegex(ValueError, '像素不一致'):
            prepare(annotation([specimen, source, *counterpart]), 'none_bone')

    def test_holes_random_fragments_exact(self):
        rng=np.random.default_rng(941)
        fixtures=[]
        for _ in range(80): fixtures.append(rng.random((32,40))>.48)
        ring = np.ones((80,90),dtype=bool)
        ring[4:10,5:20]=False; ring[15:70,30:70]=False; ring[25:60,40:60]=True
        fixtures.extend([ring,np.eye(40,dtype=bool),np.ones((1,1),dtype=bool),np.zeros((3,4),dtype=bool)])
        for mask in fixtures:
            shapes=[make_shape('bone',p) for p in editable_polygons(mask)]
            actual=region_from_shapes(shapes,(mask.shape[1],mask.shape[0]))
            self.assertTrue(np.array_equal(mask,actual))
            self.assertTrue(all(s['shape_type']=='polygon' and len(s['points'])>=3 for s in shapes))

    def test_generated_marker_never_discards_edits(self):
        shape = box('bone',5,5,20,20)
        shape['generated_by']='specimen-mask-converter'
        a=annotation([box('specimen',0,0,40,40),shape])
        result=optimize(prepare(a),0)
        self.assertEqual(result.mask[10,10],1)
        document,_=export_document(result,Path('optimized/test.json'))
        a.document=document
        second=optimize(prepare(a),0)
        self.assertTrue(np.array_equal(result.mask,second.mask))
        # Deliberate edit adds an explicit ignore shape; it must survive reimport.
        document['shapes'].append(box('ignore',8,8,12,12))
        third=optimize(prepare(a),0)
        self.assertEqual(third.mask[10,10],255)

    def test_zero_tissue_all_ignore(self):
        a=annotation([box('specimen',0,0,20,20),box('ignore',0,0,20,20)])
        result=optimize(prepare(a),100)
        document,_=export_document(result,Path('out.json'))
        a.document=document
        self.assertTrue(np.array_equal(result.mask,optimize(prepare(a),100).mask))

    def test_legacy_mask_roundtrip(self):
        image=Image.new('L',(5,5),1); buffer=BytesIO(); image.save(buffer,format='PNG')
        a=annotation([box('specimen',0,0,40,40),{'label':'bone','shape_type':'mask','points':[[3,3],[7,7]],'mask':base64.b64encode(buffer.getvalue()).decode()}])
        result=optimize(prepare(a),0)
        self.assertEqual(int(np.count_nonzero(result.mask==1)),25)

    def test_paths_saving_and_source_protection(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp).resolve(); (root/'photos').mkdir(); Image.new('RGB',(64,48)).save(root/'photos/photo.png')
            manual=root/'annotations/manual/group'; manual.mkdir(parents=True)
            a=annotation([box('specimen',0,0,50,40),box('bone',10,10,20,20)])
            a.document['imagePath']='../../photos/photo.png'  # old path before manual folder was added
            source=manual/'test.json'; source.write_text(json.dumps(a.document),encoding='utf-8')
            original=source.read_bytes()
            loaded=load_annotation(source)
            self.assertEqual(loaded.image_path,root/'photos/photo.png')
            out=root/'optimized/group/test.json'
            first,report=process_file(source,out)
            second,_=process_file(source,out)
            self.assertNotEqual(first,second)
            self.assertEqual(source.read_bytes(),original)
            self.assertEqual(load_annotation(first).image_path,root/'photos/photo.png')
            with self.assertRaises(ValueError): process_file(source,source)
            self.assertEqual(report['roundtrip_pixel_differences'],0)

    def test_plan_nested_and_collision(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp).resolve()
            jobs=plan_files([root/'input/a/x.json',root/'input/b/x.json'],root/'out',root/'input')
            self.assertEqual(jobs[0][1],root/'out/a/x_优化版.json')
            flat = plan_files([root/'a/x.json',root/'b/x.json'],root/'out')
            self.assertEqual([target.name for _, target in flat], ['x_优化版.json', 'x_优化版__2.json'])
            self.assertEqual(plan_files([flat[0][1]],root/'other')[0][1].name, 'x_优化版.json')

    def test_training_png_all_layouts_and_palettes_match_training_ids(self):
        data = annotation([box('specimen', 3, 3, 60, 40), box('bone', 15, 10, 35, 26),
                           box('ignore', 24, 20, 30, 25)])
        expected = optimize(prepare(data), 0, thin_gap_width=0).mask
        self.assertEqual(set(np.unique(expected)), {0, 1, 2, 255})
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data.image.save(root/'photo.png')
            source = root/'draft.json'
            source.write_text(json.dumps(data.document))
            for layout in ('layered', 'independent'):
                saved, _ = process_file(source, root/(layout+'.json'), 0, thin_gap_width=0, layout=layout)
                loaded, mask = load_training_mask(saved)
                for colors in (None, COLORS, {**COLORS, 1: (243, 141, 39)}):
                    path = save_training_mask(loaded, mask, root/'masks', colors=colors)
                    with Image.open(path) as png:
                        self.assertEqual(png.mode, 'P' if colors else 'L')
                        np.testing.assert_array_equal(np.array(png), expected)
                        if colors:
                            for v, color in colors.items():
                                self.assertEqual(tuple(png.getpalette()[3*v:3*v+3]), color)
                saved.write_text(saved.read_text('utf8') + ' ', 'utf8')
                with self.assertRaisesRegex(ValueError, '重新导入'):
                    save_training_mask(loaded, mask, root/'stale')
            self.assertEqual(len(list((root/'masks').glob('*.png'))), 6)
            self.assertFalse(list((root/'stale').glob('*')))

    def test_exif_and_embedded_precedence(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp).resolve()
            photo=Image.new('RGB',(20,30),'red'); exif=Image.Exif(); exif[274]=6
            photo.save(root/'photo.jpg',exif=exif)
            doc=annotation([box('specimen',0,0,29,19),box('bone',1,1,10,10)],(30,20)).document
            doc['imagePath']='photo.jpg'
            source=root/'sample.json'; source.write_text(json.dumps(doc))
            loaded=load_annotation(source)
            self.assertEqual(loaded.size,(30,20))
            data=BytesIO();Image.new('RGB',(30,20),'blue').save(data,format='PNG')
            doc['imageData']=base64.b64encode(data.getvalue()).decode()
            source.write_text(json.dumps(doc))
            loaded=load_annotation(source)
            self.assertEqual(loaded.image.getpixel((0,0)),(0,0,255))
            optimized,_=export_document(optimize(prepare(loaded),0),root/'out/sample.json')
            self.assertEqual(optimized['imageData'],doc['imageData'])

    def test_photo_above_pillow_default_is_loaded_at_original_size(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            Image.new('RGB', (64, 48), 'red').save(root / 'photo.png')
            source = root / 'input.json'
            doc = annotation([box('specimen', 10, 20, 25, 35), box('bone', 12, 22, 13, 23)]).document
            source.write_text(json.dumps(doc), encoding='utf-8')
            with patch.object(Image, 'MAX_IMAGE_PIXELS', 1000):
                loaded = load_annotation(source)
                self.assertEqual(Image.MAX_IMAGE_PIXELS, 1000)
            result = optimize(prepare(loaded), 4, thin_gap_width=0)
            self.assertEqual(loaded.image.size, (64, 48))
            self.assertEqual(loaded.image.getpixel((63, 47)), (255, 0, 0))
            self.assertEqual(result.mask[22, 12], 255)
            self.assertEqual(result.mask[0, 0], 0)
            self.assertEqual(result.report['small_regions_to_ignore']['bone']['pixels'], 4)
            doc['imageWidth'] = 20000
            doc['imageHeight'] = 20000
            source.write_text(json.dumps(doc), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, '超过处理上限'):
                load_annotation(source)

    def test_failed_write_leaves_no_partial_file(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp).resolve(); dest=root/'test.json'
            with self.assertRaises(ValueError):write_new_json({'invalid':float('nan')},dest,root/'source.json')
            self.assertFalse(dest.exists())
            self.assertEqual(list(root.iterdir()),[])


if __name__=='__main__': unittest.main(verbosity=2)
