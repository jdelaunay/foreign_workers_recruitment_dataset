# Resident Agent
Our agent aims to generate exact and optimal processes for both the HR and the applicant for recruiting a foreign worker in France. It uses RAG to extract legal basis and processes to source its information.

## Sources
Legal sources are obtained from [MediaTech](https://huggingface.co/collections/AgentPublic/mediatech), a collection of public datasets from the French administration.
### Bilateral agreements
France has signed bilateral agreements with several countries that establish specific conditions for the admission and employment of foreign workers. These agreements often provide more favorable terms than the standard immigration procedures. Countries with bilateral agreements include Algeria, Tunisia, Morocco, Senegal, Gabon, Benin, Burkina Faso, Cameroon, Central African Republic, Congo, Ivory Coast, Mali, Mauritania, Niger, Togo, and former Yugoslavia republics.

Those are contained in the [AgentPublic/legi dataset](https://huggingface.co/datasets/AgentPublic/legi), which we filter to keep only the "in effect" or "modified" agreements.

**Associtated tool**: BilateralRAGTool

### CESEDA
The Code de l'Entrée et du Séjour des Étrangers et du Droit d'Asile (CESEDA) is the primary legal framework governing the entry, residence, and asylum rights of foreign nationals in France. It consolidates all regulations related to immigration, residence permits, work authorizations, and related administrative procedures.

Those are contained in the [AgentPublic/legi dataset](https://huggingface.co/datasets/AgentPublic/legi), which we filter to keep only the keep only the "in effect" or "modified" articles from CESEDA.

**Associated tool**: CESEDARAGTool

### Service Public
French administrative procedures and information are listed on [service-public.gouv.fr](https://www.service-public.gouv.fr). It contains information about:
- Administrative procedures (démarches)
- Citizens' rights and obligations  
- Public services and benefits
- Tax, employment, housing, family procedures.

The website is parsed and contained in the [AgentPublic/service-public](https://huggingface.co/datasets/AgentPublic/service-public) dataset.

**Associated tool**: ServicePublicRAGTool

### Préfecture specific processes
Each prefecture in France may have specific procedures and requirements for processing residence permit applications. These local variations can affect processing times, required documentation, and application procedures. It's important to consult the relevant prefecture's website for jurisdiction-specific information.

**Associated tools:**
- PrefectureInfoTool: Retrieves prefecture (French administrative region) information from a postal code. The tool returns the prefecture's official URL and address. Gets its information from [AgentPublic/state-administrations-directory](https://huggingface.co/datasets/AgentPublic/state-administrations-directory)
- DomainRestrictedSearchTool: A search tool that restricts results to a specific domain.
- HierarchicalSemanticVisitWebpageTool: Enhanced version of VisitWebpageTool that uses hierarchical parsing for semantic search. Based on: [this article by Laurent Kubaski](https://medium.com/@laurentkubaski/smolagents-extending-visitwebpagetool-to-implement-semantic-search-with-a-sentence-transformer-cada17e056b4). Instead of splitting content into individual sentences, this:
    1. Parses the document into a hierarchical structure (sections, subsections)
    2. Preserves heading context and relationships
    3. Performs semantic search on structured content blocks
    4. Returns relevant sections with their full hierarchical context.

## Agent's workflow
![Resident Agent workflow diagram](./img/reasoning_agent.png)
