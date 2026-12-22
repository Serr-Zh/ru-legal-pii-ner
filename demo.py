"""Compare a rule prediction with a synthetic reference, without model weights."""
from src.gpn_v5.error_analysis import analyze_document
from src.models.address_rules import AddressRulesAdapter


def main():
    address = 'г. Омск, ул. Мира, д. 7'
    text = f'Место передачи: {address}.'
    start = text.index(address)
    reference = dict(label='ADDRESS', start=start, end=start + len(address), text=address)
    spans = AddressRulesAdapter().predict(text)
    result = analyze_document(dict(doc_id='demo', text=text, spans=[reference]),
                              dict(doc_id='demo', spans=spans))
    if [text[s['start']:s['end']] for s in spans] != [address]:
        raise SystemExit('Unexpected address boundaries')
    print('ADDRESS:', address)
    print('Strict:', result['entity_exact']['ADDRESS'])


if __name__ == '__main__':
    main()
