-- Sets the names in prose in the wordmark face (assets/brand.scss).
-- **hessiankit** is one word in the text colour. **laplacekit** follows its
-- own wordmark: "laplace" plain, "kit" bold in laplacekit's colour.
-- Code spans and plain text are left alone.

function Strong(el)
  if #el.content ~= 1 or el.content[1].t ~= "Str" then
    return nil
  end

  local name = el.content[1].text

  if name == "hessiankit" then
    return pandoc.Span({ pandoc.Str(name) }, { class = "brand" })
  end

  if name == "laplacekit" then
    local content = { pandoc.Str("laplace"), pandoc.Strong({ pandoc.Str("kit") }) }
    return pandoc.Span(content, { class = "brand brand-laplacekit" })
  end
end
