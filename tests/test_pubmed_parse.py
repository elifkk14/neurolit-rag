from pathlib import Path

from ingest.pubmed import parse_articles

FIXTURE = Path(__file__).parent / "fixtures" / "efetch_sample.xml"


def _parsed():
    return {a.pmid: a for a in parse_articles(FIXTURE.read_text())}


def test_records_without_abstract_are_skipped():
    assert set(_parsed()) == {"11111111", "22222222"}


def test_structured_abstract_keeps_labels_and_nested_text():
    a = _parsed()["11111111"]
    assert a.title == "Amyloid PET in early Alzheimer disease."
    assert a.abstract == "BACKGROUND: Amyloid accumulates early.\nRESULTS: Tau PET tracked 18F decline."
    assert a.year == 2021
    assert a.journal == "Journal of Test Neuroimaging"


def test_medline_date_falls_back_to_first_four_digits():
    assert _parsed()["22222222"].year == 2019


def test_parse_years():
    from ingest.pubmed import parse_years

    assert parse_years("2015-2017") == [2015, 2016, 2017]
    assert parse_years("2020") == [2020]


def test_double_escaped_entities_are_decoded():
    # The publisher escaped twice: the XML parser leaves "&beta;" as literal text.
    xml = """<PubmedArticleSet><PubmedArticle><MedlineCitation><PMID>1</PMID><Article>
      <Journal><Title>J</Title><JournalIssue><PubDate><Year>2020</Year></PubDate></JournalIssue></Journal>
      <ArticleTitle>Amyloid-&amp;beta; and tau</ArticleTitle>
      <Abstract><AbstractText>Patients&amp;rsquo; scores were &amp;amp;gt; 2 &amp;amp; stable.
      </AbstractText></Abstract>
    </Article></MedlineCitation></PubmedArticle></PubmedArticleSet>"""
    (article,) = parse_articles(xml)
    assert article.title == "Amyloid-β and tau"
    assert article.abstract == "Patients’ scores were > 2 & stable."


def test_retracted_article_is_flagged():
    xml = """<PubmedArticleSet><PubmedArticle><MedlineCitation><PMID>1</PMID><Article>
      <Journal><Title>J</Title><JournalIssue><PubDate><Year>2020</Year></PubDate></JournalIssue></Journal>
      <ArticleTitle>Some title</ArticleTitle>
      <Abstract><AbstractText>Some abstract.</AbstractText></Abstract>
      <PublicationTypeList>
        <PublicationType UI="D016441">Retracted Publication</PublicationType>
      </PublicationTypeList>
    </Article></MedlineCitation></PubmedArticle></PubmedArticleSet>"""
    (article,) = parse_articles(xml)
    assert article.is_retracted is True


def test_normal_article_is_not_flagged():
    xml = """<PubmedArticleSet><PubmedArticle><MedlineCitation><PMID>1</PMID><Article>
      <Journal><Title>J</Title><JournalIssue><PubDate><Year>2020</Year></PubDate></JournalIssue></Journal>
      <ArticleTitle>Some title</ArticleTitle>
      <Abstract><AbstractText>Some abstract.</AbstractText></Abstract>
      <PublicationTypeList>
        <PublicationType UI="D016428">Journal Article</PublicationType>
      </PublicationTypeList>
    </Article></MedlineCitation></PubmedArticle></PubmedArticleSet>"""
    (article,) = parse_articles(xml)
    assert article.is_retracted is False


def test_retraction_status_is_read_even_without_an_abstract():
    # parse_articles skips records without an abstract; a retracted paper may have lost its abstract.
    from ingest.pubmed import parse_retraction_status

    xml = """<PubmedArticleSet>
      <PubmedArticle><MedlineCitation><PMID>1</PMID><Article><PublicationTypeList>
        <PublicationType UI="D016428">Journal Article</PublicationType>
        <PublicationType UI="D016441">Retracted Publication</PublicationType>
      </PublicationTypeList></Article></MedlineCitation></PubmedArticle>
      <PubmedArticle><MedlineCitation><PMID>2</PMID><Article><PublicationTypeList>
        <PublicationType UI="D016428">Journal Article</PublicationType>
      </PublicationTypeList></Article></MedlineCitation></PubmedArticle>
    </PubmedArticleSet>"""
    assert parse_retraction_status(xml) == {"1": True, "2": False}
