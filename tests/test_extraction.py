import csv
from pathlib import Path
import tempfile
import unittest
from scripts.extract_argus_features import csv_to_csv, canonical_header, validate_fields, validate_metadata
from scripts.argus_fields import DEFAULT_FIELDS


class ExtractionTests(unittest.TestCase):
    def test_csv_tokens_and_order(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root/'raw.csv'
            source.write_text('Dur,Proto,TcpOpt,SrcPkts\n\n1.250,tcp, M     T ,0\n,man,"a,b",2\n', encoding='utf-8')
            stats = csv_to_csv(source, root/'out.csv', ['dur', 'proto', 'tcpopt', 'spkts'])
            with (root/'out.csv').open(newline='', encoding='utf-8') as stream:
                rows = list(csv.reader(stream))
            self.assertEqual(rows[1:], [['1.250', 'tcp', 'M     T', '0'], ['', 'man', 'a,b', '2']])
            self.assertEqual(stats['rows'], 2)
            self.assertEqual(stats['missing_fields']['dur'], 1)
            with self.assertRaises(FileExistsError):
                csv_to_csv(source, root/'out.csv', ['dur', 'proto', 'tcpopt', 'spkts'])

    def test_csv_rejects_schema_and_bad_rows(self):
        cases = ['Proto,Dur\nudp,1\n', 'Dur,Dur\n1,2\n', '1,udp\n',
                 'Dur,Proto\n1,udp,extra\n', 'Dur,Proto\n1\n', 'Dur,Proto\n',
                 'Dur,Proto\n"unterminated,udp\n']
        for text in cases:
            with self.subTest(text=text), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                (root/'raw.csv').write_text(text, encoding='utf-8')
                with self.assertRaises((ValueError, csv.Error)):
                    csv_to_csv(root/'raw.csv', root/'out.csv', ['dur', 'proto'])

    def test_actual_display_aliases(self):
        names = ['SRange', 'ERange', 'NStrok', 'sNStrok', 'dNStrok', 'TotAppByte',
                 'SrcRetra', 'DstRetra', 'pRetran', 'DstJitter']
        self.assertEqual([canonical_header(n) for n in names],
                         ['srng', 'erng', 'nstroke', 'snstroke', 'dnstroke', 'appbytes',
                          'sretrans', 'dretrans', 'pretrans', 'djit'])

    def test_schema(self):
        self.assertEqual(len(DEFAULT_FIELDS), 88)
        self.assertEqual(len(set(DEFAULT_FIELDS)), 88)
        self.assertEqual(validate_fields(DEFAULT_FIELDS), DEFAULT_FIELDS)
        for fields in [[], ['dur', 'dur'], ['label']]:
            with self.assertRaises(ValueError):
                validate_fields(fields)

    def test_metadata_alignment(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'metadata.csv'
            path.write_text('row_index,label,client_id,group_id,split\n0,0,a,g1,train\n', encoding='utf-8')
            self.assertFalse(validate_metadata(path, 1)['copied'])
            with self.assertRaises(ValueError):
                validate_metadata(path, 2)
            path.write_text('row_index,label,client_id,group_id,split\n1,0,a,g1,train\n', encoding='utf-8')
            with self.assertRaises(ValueError):
                validate_metadata(path, 1)


if __name__ == '__main__':
    unittest.main()
