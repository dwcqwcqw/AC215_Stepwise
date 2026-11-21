"""Shared deterministic rubric and assessment fixtures."""

ESSAY='Public transport can connect residents to employers. Reliable buses reduce commuting costs. This also helps residents reach more jobs without paying for a private car.'
def fixture():
    chunks=[];cards=[]
    for code,count in [('TR',5),('CC',5),('LR',6),('GRA',4)]:
        for band in range(10):chunks.append(dict(chunk_id=f'{code}-band-{band}',criterion=code,band=band,kind='band_descriptor',task='academic_task_2',statements=[dict(statement_id=f'{code}-B{band}-S1',chunk_id=f'{code}-statement-{band}',text=f'Official Band {band} requirement.',conditional=band<=1,limiting_features=[])]))
        for n in range(1,count+1):chunks.append(dict(chunk_id=f'{code}-detail-{n}',criterion=code,band=None,kind='subcriterion',subcriterion_id=f'{code}-{n}',text='Header\nOfficial check',task='academic_task_2'))
        cards.append(dict(criterion=code,score=6,rationale='The response shows some development but needs more detailed support.',higher_band_gap='More precise support would be needed to sustain the next band.',title='Develop your argument',essay_quote='Public transport can connect residents to employers.',next_step='Explain how the connection changes access to jobs.',example=dict(before='Reliable buses reduce commuting costs.',after='Reliable, affordable buses can reduce commuting costs for low-income workers.'),source_ids=[f'{code}-band-6',f'{code}-band-7',f'{code}-detail-1'],subcriteria=[dict(subcriterion_id=f'{code}-{n}',judgment='develop',explanation='This passage needs a more precise example.',essay_quote='Reliable buses reduce commuting costs.') for n in range(1,count+1)]))
    for card in cards:
        card['band_reviews']=[dict(band=b,checks=[dict(statement_id=f"{card['criterion']}-B{b}-S1",match='meets' if 1<=b<=6 else 'not_met',explanation='The essay demonstrates this level of development.',essay_quote='Reliable buses reduce commuting costs.')],limiters=[]) for b in range(10)]
    return {'summary':'A relevant response with opportunities to develop examples.','criteria':cards},{'chunks':chunks,'index_id':'test-index'}
