# Szablon sprawozdania laboratoryjnego

**Przedmiot:** Uczenie głębokie w systemach rozpoznawania i przetwarzania mowy
**Zajęcia nr / temat:** 9 / Klasyfikacja tekstu i analiza sentymentu
**Autor / grupa:** Mateusz Pluta / GL 5.03
**Data:** 10.12.2026r.

## 1. Cel ćwiczenia

Sprawdzenie, czy model domenowy (finanse) lepiej rozpoznaje sentyment w swojej domenie i jak radzi sobie poza nią, oraz porównanie go z polskim modelem odniesienia na tych samych zdaniach.

## 2. Metoda i implementacja

- **Narzędzia:** Python, Hugging Face Transformers, scikit-learn (accuracy, F1-macro, macierz pomyłek, classification_report), pandas, Matplotlib.
- **Notatnik:** https://github.com/mattty1/Speech-Recognition.git 
- **Zbiór:** 30 własnych, krótkich zdań po polsku (po 5 pozytywnych, neutralnych i negatywnych w części ogólnej i domenowej). Domena: finanse. Część ogólna to wypowiedzi z codziennych sytuacji poza finansami, a domenowa to zdania typowe dla wiadomości finansowych. Etykiety przypisano ręcznie przed uruchomieniem modeli.
- **Etykietowanie:** w części ogólnej oceniano wydźwięk z perspektywy autora wypowiedzi, a w domenowej to, czy wiadomość jest korzystna, obojętna czy niekorzystna dla opisywanej spółki. Opinie mieszane oznaczano według dominującej oceny, a gdy pochwała i krytyka miały podobną wagę (zdania 10 i 25), jako neutralne.
- **Modele:** odniesienia Voicelab/herbert-base-cased-sentiment i domenowy bardsai/finance-sentiment-pl-base.
- **Klasy modeli:** model odniesienia zwraca klasy negative, neutral, positive, a domenowy positive, neutral, negative. Przekształcono je do wspólnego zestawu: positive → pozytywny, neutral → neutralny, negative → negatywny.

## 3. Wyniki

**Cały zbiór (30 zdań).**

| Model | Accuracy | F1-macro |
|---|---|---|
| odniesienia (herbert) | 0.800 | 0.800 |
| domenowy (finanse) | 0.733 | 0.740 |

Macierze pomyłek (wiersze: etykieta ręczna, kolumny: predykcja, ta sama kolejność klas).

Model odniesienia:

```
           pozytywny  neutralny  negatywny
pozytywny          8          2          0
neutralny          2          7          1
negatywny          0          1          9
```

Model domenowy:

```
           pozytywny  neutralny  negatywny
pozytywny          7          3          0
neutralny          1          9          0
negatywny          0          4          6
```

![alt text](macierze_pomylek.png)

Metryki klas:

| Model | Klasa | Precision | Recall | F1 |
|---|---|---|---|---|
| odniesienia | pozytywny | 0.800 | 0.800 | 0.800 |
| odniesienia | neutralny | 0.700 | 0.700 | 0.700 |
| odniesienia | negatywny | 0.900 | 0.900 | 0.900 |
| domenowy | pozytywny | 0.875 | 0.700 | 0.778 |
| domenowy | neutralny | 0.562 | 0.900 | 0.692 |
| domenowy | negatywny | 1.000 | 0.600 | 0.750 |

**Osobno dla części zbioru.**

| Część | Model | Trafienia | Accuracy | F1-macro |
|---|---|---|---|---|
| ogólna | odniesienia | 12/15 | 0.800 | 0.792 |
| ogólna | domenowy | 11/15 | 0.733 | 0.738 |
| domenowa | odniesienia | 12/15 | 0.800 | 0.798 |
| domenowa | domenowy | 11/15 | 0.733 | 0.739 |

**Zdania trudne i łatwe** (uzupełnienie):

| Model | Trudne (9 zdań) | Łatwe (21 zdań) |
|---|---|---|
| odniesienia | 9/9 | 15/21 |
| domenowy | 3/9 | 19/21 |

**Zdania i predykcje** (pogrubiono błędne predykcje):

| Nr | Zdanie | Część | Etykieta ręczna | Model odniesienia | Model domenowy | Trudność |
|---|---|---|---|---|---|---|
| 1 | Wczoraj świetnie bawiłem się na urodzinach siostry. | ogólna | pozytywny | pozytywny | pozytywny | - |
| 2 | Dzięki za pomoc, naprawdę uratowałeś mi dzień! | ogólna | pozytywny | pozytywny | pozytywny | - |
| 3 | Wreszcie wyszło słońce, a spacer po parku był bardzo przyjemny. | ogólna | pozytywny | pozytywny | pozytywny | - |
| 4 | Nie można powiedzieć, że wieczór był nudny, śmialiśmy się do rana. | ogólna | pozytywny | pozytywny | **neutralny** | negacja |
| 5 | Po rozmowie z lekarzem odetchnęłam z ulgą. | ogólna | pozytywny | pozytywny | **neutralny** | ocena pośrednia |
| 6 | Autobus odjeżdża z przystanku o godzinie 7:15. | ogólna | neutralny | **negatywny** | neutralny | - |
| 7 | W sobotę jedziemy do rodziców na obiad. | ogólna | neutralny | neutralny | neutralny | - |
| 8 | Spotkanie zespołu odbędzie się w sali numer cztery. | ogólna | neutralny | neutralny | neutralny | - |
| 9 | Jutro w Krakowie ma być pochmurno, około dziesięciu stopni. | ogólna | neutralny | **pozytywny** | neutralny | - |
| 10 | Mieszkanie jest ciche, ale bardzo małe. | ogólna | neutralny | neutralny | neutralny | pochwała i krytyka |
| 11 | Strasznie boli mnie głowa i nie mogę się skupić. | ogólna | negatywny | negatywny | negatywny | - |
| 12 | Sąsiedzi znowu hałasowali całą noc, jestem wściekły. | ogólna | negatywny | negatywny | negatywny | - |
| 13 | Spóźniłem się na ważne spotkanie i szef był niezadowolony. | ogólna | negatywny | **neutralny** | negatywny | - |
| 14 | Wspaniale, znowu stoję godzinę w korku. | ogólna | negatywny | negatywny | **neutralny** | ironia |
| 15 | Nie dotarł na spotkanie i nawet nie zadzwonił. | ogólna | negatywny | negatywny | **neutralny** | ocena pośrednia |
| 16 | Przychody grupy wzrosły w trzecim kwartale o 22 proc. rok do roku. | domenowa | pozytywny | pozytywny | pozytywny | - |
| 17 | Spółka podniosła prognozę zysku netto na ten rok o 15 proc. | domenowa | pozytywny | **neutralny** | pozytywny | - |
| 18 | Spółka podpisała kontrakt o wartości 200 mln zł z największym klientem. | domenowa | pozytywny | pozytywny | **neutralny** | - |
| 19 | Zarząd zapowiedział wypłatę dywidendy wyższej niż przed rokiem. | domenowa | pozytywny | **neutralny** | pozytywny | - |
| 20 | Strata netto okazała się mniejsza od oczekiwań analityków. | domenowa | pozytywny | pozytywny | pozytywny | ocena pośrednia |
| 21 | Walne zgromadzenie akcjonariuszy odbędzie się 25 czerwca w Warszawie. | domenowa | neutralny | neutralny | neutralny | - |
| 22 | Spółka opublikuje raport kwartalny w przyszłym tygodniu. | domenowa | neutralny | neutralny | neutralny | - |
| 23 | Spółka ma siedzibę w Warszawie i zatrudnia około 300 osób. | domenowa | neutralny | **pozytywny** | neutralny | - |
| 24 | Kurs akcji zamknął sesję na poziomie 48,50 zł. | domenowa | neutralny | neutralny | neutralny | - |
| 25 | Przychody wzrosły o 8 proc., jednak zysk operacyjny spadł o 8 proc. | domenowa | neutralny | neutralny | **pozytywny** | pochwała i krytyka |
| 26 | Zysk netto spadł w drugim kwartale o 40 proc. rok do roku. | domenowa | negatywny | negatywny | negatywny | - |
| 27 | Agencja ratingowa obniżyła ocenę kredytową spółki. | domenowa | negatywny | negatywny | negatywny | - |
| 28 | Spółka złożyła wniosek o ogłoszenie upadłości. | domenowa | negatywny | negatywny | **neutralny** | - |
| 29 | Zarząd nie zdołał zrealizować planu sprzedaży na ten rok. | domenowa | negatywny | negatywny | **neutralny** | negacja |
| 30 | Spółka wycofała się z emisji akcji z powodu niskiego popytu inwestorów. | domenowa | negatywny | negatywny | negatywny | ocena pośrednia |

## 4. Analiza i interpretacja

Omówione przypadki błędne i rozbieżne:

- **14. Wspaniale, znowu stoję godzinę w korku.** (ręczna: negatywny, odniesienia: negatywny, domenowy: **neutralny**). Ironia: pochwała (wspaniale) kontrastuje z negatywną sytuacją. Model odniesienia trafił, prawdopodobnie dzięki negatywnym słowom (znowu, korek), a domenowy nie zna takiego języka i uznał zdanie za neutralne.
- **29. Zarząd nie zdołał zrealizować planu sprzedaży na ten rok.** (ręczna: negatywny, odniesienia: negatywny, domenowy: **neutralny**). Negacja z oceną pośrednią: wydźwięk wynika z niespełnienia planu, a nie z wyraźnie negatywnego słowa. Model domenowy potraktował to jak spokojną informację.
- **28. Spółka złożyła wniosek o ogłoszenie upadłości.** (ręczna: negatywny, odniesienia: negatywny, domenowy: **neutralny**). Zdanie jest jednoznacznie niekorzystne dla spółki, ale ma urzędowy, rzeczowy styl. Możliwe, że model domenowy kojarzy takie sformułowania z neutralnymi komunikatami formalnymi (to przypuszczenie).
- **19. Zarząd zapowiedział wypłatę dywidendy wyższej niż przed rokiem.** (ręczna: pozytywny, odniesienia: **neutralny**, domenowy: pozytywny). Tu specjalizacja pomogła: zdanie nie ma słów oceniających, a korzystność wynika z wiedzy o finansach, którą ma model domenowy. Podobnie w zdaniu 17 (prognoza zysku).
- **25. Przychody wzrosły o 8 proc., jednak zysk operacyjny spadł o 8 proc.** (ręczna: neutralny, odniesienia: neutralny, domenowy: **pozytywny**). Pochwała połączona z krytyką o podobnej wadze. Model domenowy zwrócił uwagę na wzrost przychodów, a model odniesienia ocenił zdanie jako zrównoważone.

Porównanie modeli:

- **Która część zbioru:** oba modele wypadają tak samo w obu częściach (odniesienia 12/15, domenowy 11/15), więc żaden nie ma wyraźnie lepszej części. Model domenowy nie okazał się lepszy w swojej domenie: w części domenowej ma o jedno trafienie mniej niż model odniesienia (6.7 p.p.).
- **Mylone klasy:** model odniesienia myli głównie klasy sąsiednie, bez wyraźnego wzorca (pozytywny ↔ neutralny po 2 razy, neutralny → negatywny i negatywny → neutralny po 1 razie). Model domenowy ma wyraźną skłonność do klasy neutralnej: 7 z 8 jego błędów to predykcja neutralna (3 zdania pozytywne i 4 negatywne uznane za neutralne), stąd recall klasy neutralnej 0.900 przy precision 0.562 i recall klasy negatywnej 0.600. Żaden model nie pomylił klasy pozytywnej z negatywną.
- **Zdania trudne i łatwe:** model odniesienia trafił wszystkie 9 trudnych zdań, a domenowy tylko 3, za to na zdaniach łatwych domenowy jest lepszy (19/21 vs 15/21). Model odniesienia myli się więc na zdaniach prostych, ale rzeczowych (np. 6. Autobus odjeżdża z przystanku o godzinie 7:15. uznał za negatywne, a 23. o siedzibie spółki za pozytywne), a domenowy na zdaniach, gdzie wydźwięk wymaga rozpoznania negacji, ironii lub oceny pośredniej.
- **Czy specjalizacja pomogła:** tylko częściowo. Pomogła przy zdaniach finansowych bez słów oceniających (17, 19), ale ogółem model domenowy ma niższe accuracy (0.733 vs 0.800) i F1-macro (0.740 vs 0.800), również w swojej domenie.
- **Wielkość próbki:** w części liczącej 15 zdań jedno trafienie zmienia accuracy o ok. 6.7 punktu procentowego, a w całym zbiorze (30 zdań) o ok. 3.3 punktu procentowego. Różnica między modelami to jedno zdanie w każdej części, czyli dwa w całym zbiorze (24 vs 22 trafienia, ok. 6.7 p.p.), więc nie jest wystarczającym dowodem przewagi. Trudnych zdań jest tylko 9, więc 9/9 i 3/9 też należy traktować ostrożnie.
- **Ograniczenia:** mały zbiór napisany samodzielnie, etykiety przypisywała jedna osoba, a zdania z opiniami mieszanymi (10, 25) są z natury sporne. Przyczyny błędów to przypuszczenia, bo nie badano modeli głębiej.

## 5. Wnioski

- Na tym zbiorze model odniesienia (accuracy 0.800, F1-macro 0.800) wypadł lepiej niż domenowy (0.733, 0.740), także w części finansowej (12/15 vs 11/15). Specjalizacja nie okazała się więc w tym eksperymencie przewagą, choć różnica to tylko jedno zdanie w części, czyli mieści się w granicach szumu.
- Modele mają różne słabe strony: odniesienia radzi sobie z trudnymi zdaniami (9/9), ale myli się na rzeczowych, a domenowy lepiej ocenia zwykłe zdania (19/21), lecz przy negacji, ironii i ocenie pośredniej zbyt często odpowiada neutralnie.
- Wnioski są wstępne ze względu na małą próbę. Poprawę wiarygodności dałby większy zbiór, kilku niezależnych annotatorów i więcej trudnych zdań z domeny finansowej.

---

## Kryteria oceny (rubryka)

| Element | Waga |
|---|---|
| Poprawność implementacji | 40% |
| Wyniki i ich interpretacja | 30% |
| Czytelność kodu (PEP8, komentarze) | 20% |
| Wnioski | 10% |

Próg zaliczenia sprawozdań (O1): 90%. Oddanie: do tygodnia po zajęciach.

---

Prowadzący: dr Tomasz Cieplak / mgr inż. Patryk Marek, Rok akademicki: 2026/27
