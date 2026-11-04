"""Independent synthetic cases; no dataset or model dependencies are loaded."""

import unittest

from src.models.address_rules import AddressRulesAdapter


class AddressRulesTests(unittest.TestCase):
    def setUp(self):
        self.adapter = AddressRulesAdapter()

    def assert_addresses(self, text, expected):
        predictions = self.adapter.predict(text)
        self.assertEqual([item['text'] for item in predictions], expected)
        previous_end = 0
        for item in predictions:
            self.assertEqual(
                set(item), {'start', 'end', 'text', 'label', 'raw_label'}
            )
            self.assertIs(type(item['start']), int)
            self.assertIs(type(item['end']), int)
            self.assertGreaterEqual(item['start'], previous_end)
            self.assertGreater(item['end'], item['start'])
            self.assertLessEqual(item['end'], len(text))
            self.assertEqual(text[item['start']:item['end']], item['text'])
            self.assertEqual(item['label'], 'ADDRESS')
            self.assertEqual(item['raw_label'], 'ADDRESS')
            previous_end = item['end']
        return predictions

    def test_metadata(self):
        self.assertEqual(self.adapter.metadata(), {
            'library_version': 'stdlib',
            'model_version': '1.0.0',
            'weights': None,
        })

    def test_street_and_house_forms(self):
        addresses = [
            'ул. Ольховая, д. 17',
            'улица Лунных Фонарей, дом 24',
            'проспект Маячный 63',
            'пр-т Тихий, 9',
            'пер. Медовый, д. 5А',
            'бульвар Солнечный, 12/3',
            'шоссе Лазурное, дом 40-42',
            'наб. Жемчужная, 6',
            'проезд Берёзовый, д. 2б',
            'ул. 9 Января, д. 31',
            'ул. 1905 года, дом 8',
            'ул. 3-я Садовая, 14',
            'УЛ. ЯНТАРНАЯ, Д. 22',
            'ул.тихая,д.7',
        ]
        for address in addresses:
            with self.subTest(address=address):
                self.assert_addresses(f'Доставка: {address}.', [address])

    def test_city_region_and_units(self):
        addresses = [
            'г. Ветлоград, ул. Кленовая, д. 13, корп. 2, кв. 45',
            'Северная область, город Тихозёрск, улица Мятная, дом 6, '
            'корпус Б, квартира 12',
            'Республика Лесная, г. Новый Берег, пр-т Морской, 28, к. 3, '
            'стр. 1, кв. 4',
            'Лазурный край, ул. Камышовая, 11',
            'обл. Сосновая, г. Ёлочный, пер. Тенистый, д. 8',
            'ул. Островная, д. 15, строение 2, квартира 7',
            'г.Ёлочный,ул.Мятная,д.7,корп.Б,кв.2',
        ]
        for address in addresses:
            with self.subTest(address=address):
                self.assert_addresses(f'Адрес: ({address}); получатель.', [address])

    def test_incomplete_and_unrelated_texts(self):
        for text in [
            '',
            'Встреча состоится в городе Ветлоград.',
            'Нужна улица Кленовая без номера дома.',
            'г. Тихозёрск, ул. Мятная',
            'Дом 13, корпус 2, квартира 45.',
            'г. Новый Берег, дом 28',
            'Кленовая, дом 13',
            'На улице красиво, осталось 17 минут.',
            'переулица Мятная, д. 13',
            'улицаМятная, д. 13',
        ]:
            with self.subTest(text=text):
                self.assert_addresses(text, [])

    def test_multiple_addresses(self):
        first = 'г. Ветлоград, ул. Ольховая, д. 17'
        second = 'пр-т Маячный 63, кв. 5'
        third = 'ул. Камышовая, 11'
        self.assert_addresses(
            f'Склад: {first}; офис: {second}. Резерв: {third}!',
            [first, second, third],
        )

    def test_repeated_addresses_have_distinct_offsets(self):
        address = 'ул. Мятная, д. 6'
        predictions = self.assert_addresses(
            f'{address}; {address}', [address, address]
        )
        self.assertEqual(predictions[0]['start'], 0)
        self.assertEqual(predictions[1]['start'], len(address) + 2)

    def test_unicode_offsets_and_nonbreaking_spaces(self):
        prefix = '\U0001f4e6 е\u0308ж и Ёж: «'
        address = 'г. Ёлочный, ул. Берёзовая, д. 7Б, кв. 9'
        text = prefix + address + '».'
        predictions = self.assert_addresses(text, [address])
        self.assertEqual(predictions[0]['start'], len(prefix))
        self.assertEqual(predictions[0]['end'], len(prefix + address))
        address = 'ул.\u00a0Берёзовая,\u00a0д.\u00a07Б'
        self.assert_addresses(address, [address])

    def test_external_punctuation_and_following_prose(self):
        address = 'ул. Ольховая, д. 17'
        self.assert_addresses(f'«{address}», и это весь адрес.', [address])
        self.assert_addresses(f'{address} и телефон не указан.', [address])

    def test_street_and_house_must_be_on_same_line(self):
        self.assert_addresses('ул. Ольховая\nд. 17', [])

    def test_predictions_do_not_share_mutable_state(self):
        address = 'ул. Мятная, 6'
        self.adapter.predict(address)[0]['label'] = 'OTHER'
        self.assert_addresses(address, [address])
        metadata = self.adapter.metadata()
        metadata['model_version'] = 'changed'
        self.assertEqual(self.adapter.metadata()['model_version'], '1.0.0')


if __name__ == '__main__':
    unittest.main()
